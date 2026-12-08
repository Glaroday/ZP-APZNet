"""
Models for Stability-Guaranteed Zero-Phase Adaptive Pole-Zero IIR ECG Denoising:
  1. StaticDiffIIR       - Fixed learnable Schur-Cohn biquad cascade (zero-phase or causal)
  2. AdaptiveDiffIIR     - Signal-adaptive Schur-Cohn biquad cascade (Stage 1 only, ~6k params)
  3. ZP_APZNet           - Full proposed Zero-Phase Adaptive Pole-Zero Network (~25k params)
                           (supports zero_phase=False for exact Causal-APZNet ablation)
  4. MatchedCNN          - Parameter-matched (~25k params) pure-CNN ablation without ZP-IIR
  5. FCN_DAE             - Published baseline (Chiang et al., IEEE Access 2019, ~80k params)
  6. DRNN                - Published baseline (Antczak, 2018, ~30k params)
  7. DeepFilter          - Published baseline (Romero et al., BSPC 2021, ~170k params)
  8. UNet1D              - Strong encoder-decoder 1D U-Net baseline (~220k params)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from diff_iir import (
    schur_cohn_to_biquad,
    apply_diff_iir_cascade,
    sym_periodic_pad_1d,
    biquad_freqz,
)


def _make_fft_grid(n_fft: int):
    freqs = torch.fft.rfftfreq(n_fft, d=1.0, dtype=torch.float32)
    w = 2.0 * math.pi * freqs
    e1 = torch.exp(-1j * w)
    e2 = torch.exp(-2j * w)
    return e1, e2


# =====================================================================
# 1. Static Differentiable Pole-Zero IIR Cascade
# =====================================================================
class StaticDiffIIR(nn.Module):
    def __init__(self, n_biquads: int = 6, pad: int = 256, n_fft: int = 1024,
                 r_max: float = 0.98, zero_phase: bool = True):
        super().__init__()
        self.n_biquads = n_biquads
        self.pad = pad
        self.n_fft = n_fft
        self.r_max = r_max
        self.zero_phase = zero_phase

        # Initialize poles across ECG spectral bands (0.5 Hz .. 60 Hz @ 360 Hz)
        self.u_pole = nn.Parameter(torch.zeros(n_biquads, 2))
        self.v_zero = nn.Parameter(torch.zeros(n_biquads, 2))
        self.log_gain = nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            # Gentle bandpass-like init: first 2 sections near DC (BW), rest mid/high freq
            init_k1 = torch.tensor([-0.92, -0.80, -0.35, 0.0, 0.35, 0.65][:n_biquads])
            init_k2 = torch.tensor([0.75, 0.55, 0.45, 0.45, 0.45, 0.55][:n_biquads])
            self.u_pole[:, 0] = torch.atanh(init_k1.clamp(-0.95, 0.95))
            self.u_pole[:, 1] = torch.atanh(init_k2.clamp(-0.95, 0.95))
            # First zero near z=+1 (DC/BW notch)
            self.v_zero[0, 0] = -1.2
            self.v_zero[0, 1] = 1.2

        e1, e2 = _make_fft_grid(n_fft)
        self.register_buffer("e1", e1)
        self.register_buffer("e2", e2)

    def get_coeffs(self, batch_size: int):
        b1, b2, a1, a2 = schur_cohn_to_biquad(self.u_pole, self.v_zero, r_max=self.r_max)
        gain = F.softplus(self.log_gain) + 1e-4
        return (
            b1.unsqueeze(0).expand(batch_size, -1),
            b2.unsqueeze(0).expand(batch_size, -1),
            a1.unsqueeze(0).expand(batch_size, -1),
            a2.unsqueeze(0).expand(batch_size, -1),
            gain.expand(batch_size),
        )

    def forward(self, x: torch.Tensor):
        with torch.amp.autocast("cuda", enabled=False):
            x1 = x.float().squeeze(1)
            b1, b2, a1, a2, gain = self.get_coeffs(x1.shape[0])
            y = apply_diff_iir_cascade(
                x1, b1, b2, a1, a2, gain, self.e1, self.e2,
                pad=self.pad, n_fft=self.n_fft, zero_phase=self.zero_phase,
            )
            return y.unsqueeze(1)


# =====================================================================
# 2. Compact Spectral-Temporal Hyper-Controller
# =====================================================================
class SpectralHyperController(nn.Module):
    """
    Lightweight (~3.5k params) spectral-temporal encoder inspecting the noisy ECG segment's
    log-magnitude spectrum and temporal envelope to predict signal-adaptive Schur-Cohn
    pole-zero parameters.
    """
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        # Spectral branch: operates on 257-bin log-magnitude RFFT (B, 1, 257)
        self.spec_net = nn.Sequential(
            nn.Conv1d(1, 12, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
            nn.Conv1d(12, 20, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(20, 24, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),  # -> (B, 24, 4) = 96
        )
        # Temporal energy summary: 4 global stats (mean, std, max-min, low-freq energy ratio)
        self.fc = nn.Sequential(
            nn.Linear(96 + 4, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
        )

    def forward(self, x1: torch.Tensor) -> torch.Tensor:
        # x1: (B, L) - keep FFT strictly float32 under AMP
        with torch.amp.autocast("cuda", enabled=False):
            x1f = x1.float()
            spec = torch.fft.rfft(x1f, dim=-1).abs()  # (B, L//2 + 1)
            log_spec = torch.log1p(spec).unsqueeze(1)
            mean = x1f.mean(dim=-1, keepdim=True)
            std = x1f.std(dim=-1, keepdim=True) + 1e-6
            ptp = x1f.amax(dim=-1, keepdim=True) - x1f.amin(dim=-1, keepdim=True)
            lf_ratio = spec[:, :3].pow(2).sum(dim=-1, keepdim=True) / (spec.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
            stats = torch.cat([mean, std, ptp, lf_ratio], dim=-1)
        sf = self.spec_net(log_spec).flatten(1)
        return self.fc(torch.cat([sf, stats.to(sf.dtype)], dim=-1))


# =====================================================================
# 3. Stage-1 Only: Signal-Adaptive Pole-Zero IIR Cascade (~6.5k params)
# =====================================================================
class AdaptiveDiffIIR(nn.Module):
    def __init__(self, n_biquads: int = 6, latent_dim: int = 32,
                 pad: int = 256, n_fft: int = 1024, r_max: float = 0.98,
                 zero_phase: bool = True):
        super().__init__()
        self.n_biquads = n_biquads
        self.pad = pad
        self.n_fft = n_fft
        self.r_max = r_max
        self.zero_phase = zero_phase

        self.controller = SpectralHyperController(latent_dim=latent_dim)
        self.base_u = nn.Parameter(torch.zeros(n_biquads, 2))
        self.base_v = nn.Parameter(torch.zeros(n_biquads, 2))
        self.base_g = nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            init_k1 = torch.tensor([-0.92, -0.80, -0.35, 0.0, 0.35, 0.65][:n_biquads])
            init_k2 = torch.tensor([0.75, 0.55, 0.45, 0.45, 0.45, 0.55][:n_biquads])
            self.base_u[:, 0] = torch.atanh(init_k1.clamp(-0.95, 0.95))
            self.base_u[:, 1] = torch.atanh(init_k2.clamp(-0.95, 0.95))
            self.base_v[0, 0] = -1.2
            self.base_v[0, 1] = 1.2

        # Predict residual delta parameters on top of quiescent filter
        self.head = nn.Linear(latent_dim, n_biquads * 4 + 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        e1, e2 = _make_fft_grid(n_fft)
        self.register_buffer("e1", e1)
        self.register_buffer("e2", e2)

    def predict_coeffs(self, x1: torch.Tensor):
        z = self.controller(x1)
        delta = self.head(z)
        du = delta[:, : self.n_biquads * 2].view(-1, self.n_biquads, 2)
        dv = delta[:, self.n_biquads * 2 : self.n_biquads * 4].view(-1, self.n_biquads, 2)
        dg = delta[:, -1]

        u = self.base_u.unsqueeze(0) + du
        v = self.base_v.unsqueeze(0) + dv
        b1, b2, a1, a2 = schur_cohn_to_biquad(u, v, r_max=self.r_max)
        gain = F.softplus(self.base_g + dg) + 1e-4
        return b1, b2, a1, a2, gain

    def forward(self, x: torch.Tensor):
        with torch.amp.autocast("cuda", enabled=False):
            x1 = x.float().squeeze(1)
            b1, b2, a1, a2, gain = self.predict_coeffs(x1)
            y = apply_diff_iir_cascade(
                x1, b1, b2, a1, a2, gain, self.e1, self.e2,
                pad=self.pad, n_fft=self.n_fft, zero_phase=self.zero_phase,
            )
            return y.unsqueeze(1)


# =====================================================================
# 4. Lightweight Multi-Scale Symmetric Depthwise-Separable Residual Block
# =====================================================================
class MultiScaleDWBlock(nn.Module):
    """
    Ultra-lightweight multi-scale depthwise-separable residual block with symmetric odd
    kernels (k = 3, 9, 21) and dilated branch (d = 2, k = 15 -> 29-sample span) to capture
    P-QRS-T morphology with ~3.5k params per block.
    """
    def __init__(self, channels: int = 24):
        super().__init__()
        c_part = channels // 4
        self.dw1 = nn.Conv1d(c_part, c_part, kernel_size=3, padding=1, groups=c_part)
        self.dw2 = nn.Conv1d(c_part, c_part, kernel_size=9, padding=4, groups=c_part)
        self.dw3 = nn.Conv1d(c_part, c_part, kernel_size=21, padding=10, groups=c_part)
        self.dw4 = nn.Conv1d(channels - 3 * c_part, channels - 3 * c_part,
                             kernel_size=15, padding=14, dilation=2, groups=channels - 3 * c_part)
        self.norm = nn.GroupNorm(4, channels)
        self.pw1 = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.pw2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.c_part = c_part

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        c = self.c_part
        y = torch.cat([
            self.dw1(h[:, :c]),
            self.dw2(h[:, c : 2 * c]),
            self.dw3(h[:, 2 * c : 3 * c]),
            self.dw4(h[:, 3 * c :]),
        ], dim=1)
        y = self.norm(y)
        # Gated Linear Unit (GLU) for sharp non-stationary artifact suppression
        a, b = self.pw1(y).chunk(2, dim=1)
        y = a * torch.sigmoid(b)
        y = self.pw2(y)
        return h + y


# =====================================================================
# 5. PROPOSED MODEL: ZP-APZNet (Zero-Phase Adaptive Pole-Zero Network)
# =====================================================================
class ZP_APZNet(nn.Module):
    """
    Stability-Guaranteed Zero-Phase Adaptive Pole-Zero IIR Network (~25k params).

    Stage 1 (Primary Adaptive ZP-IIR Cascade):
        K_main=4 cascaded Schur-Cohn biquads predict a globally denoised zero-phase ECG y0.
    Stage 2 (Adaptive ZP-IIR Subband Filterbank):
        M_bands=8 parallel Schur-Cohn biquads decompose x into M zero-phase frequency subbands U.
    Stage 3 (Lightweight Multi-Scale Subband Gating & Residual Refiner):
        Compact multi-scale depthwise-separable blocks predict smooth temporal subband gates W
        and fine residual correction dy:
            y_hat = y0 + sum_m W_m * U_m + dy.

    Setting zero_phase=False yields the exact parameter-matched Causal-APZNet ablation.
    """
    def __init__(
        self,
        n_main: int = 4,
        n_bands: int = 8,
        latent_dim: int = 32,
        hidden_ch: int = 24,
        n_blocks: int = 4,
        pad: int = 256,
        n_fft: int = 1024,
        r_max: float = 0.98,
        zero_phase: bool = True,
    ):
        super().__init__()
        self.n_main = n_main
        self.n_bands = n_bands
        self.pad = pad
        self.n_fft = n_fft
        self.r_max = r_max
        self.zero_phase = zero_phase

        # Shared spectral-temporal hyper-controller
        self.controller = SpectralHyperController(latent_dim=latent_dim)

        # Stage 1: Primary adaptive biquad cascade
        self.main_u = nn.Parameter(torch.zeros(n_main, 2))
        self.main_v = nn.Parameter(torch.zeros(n_main, 2))
        self.main_g = nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            init_k1 = torch.tensor([-0.94, -0.75, -0.10, 0.55][:n_main])
            init_k2 = torch.tensor([0.82, 0.55, 0.45, 0.55][:n_main])
            self.main_u[:, 0] = torch.atanh(init_k1.clamp(-0.95, 0.95))
            self.main_u[:, 1] = torch.atanh(init_k2.clamp(-0.95, 0.95))
            # DC/BW notch on biquad 0
            self.main_v[0, 0] = -1.2
            self.main_v[0, 1] = 1.2

        # Stage 2: Parallel adaptive subband biquads (spread across 0.3 Hz .. 120 Hz)
        self.bank_u = nn.Parameter(torch.zeros(n_bands, 2))
        self.bank_v = nn.Parameter(torch.zeros(n_bands, 2))
        self.bank_g = nn.Parameter(torch.zeros(n_bands))
        with torch.no_grad():
            # Center frequencies roughly log-spaced across [0.4 Hz, 90 Hz] at fs=360 Hz
            center_hz = torch.tensor([0.5, 1.5, 3.5, 7.0, 14.0, 25.0, 45.0, 80.0][:n_bands])
            theta = 2.0 * math.pi * center_hz / 360.0
            r_init = torch.tensor([0.92, 0.88, 0.85, 0.82, 0.80, 0.78, 0.75, 0.72][:n_bands])
            # Convert (r, theta) -> a1 = -2 r cos(theta), a2 = r^2 -> Schur-Cohn k2=a2, k1=a1/(1+a2)
            a2_init = r_init ** 2
            a1_init = -2.0 * r_init * torch.cos(theta)
            k1_init = (a1_init / (1.0 + a2_init)).clamp(-0.95, 0.95)
            k2_init = (a2_init / (r_max ** 2)).clamp(-0.95, 0.95)
            self.bank_u[:, 0] = torch.atanh(k1_init)
            self.bank_u[:, 1] = torch.atanh(k2_init)
            # Bandpass zeros (1 - z^{-2}) on mid-bands, highpass zero on band 0
            self.bank_v[:, 1] = -0.6
            self.bank_v[0, 0] = -1.0
            self.bank_v[0, 1] = 1.0

        total_iir_params = (n_main * 4 + 1) + (n_bands * 5)
        self.iir_head = nn.Linear(latent_dim, total_iir_params)
        nn.init.zeros_(self.iir_head.weight)
        nn.init.zeros_(self.iir_head.bias)

        # Stage 3: Lightweight symmetric subband gating & residual refinement
        in_ch = 2 + n_bands  # [y0, x - y0, U_1..U_M]
        self.in_proj = nn.Conv1d(in_ch, hidden_ch, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([MultiScaleDWBlock(hidden_ch) for _ in range(n_blocks)])
        # Film-like conditioning from spectral hyper-controller z into Stage 3
        self.cond_scale = nn.Linear(latent_dim, hidden_ch)
        self.cond_shift = nn.Linear(latent_dim, hidden_ch)
        nn.init.zeros_(self.cond_scale.weight)
        nn.init.zeros_(self.cond_scale.bias)
        nn.init.zeros_(self.cond_shift.weight)
        nn.init.zeros_(self.cond_shift.bias)

        self.gate_head = nn.Conv1d(hidden_ch, n_bands, kernel_size=5, padding=2)
        self.res_head = nn.Conv1d(hidden_ch, 1, kernel_size=5, padding=2)

        e1, e2 = _make_fft_grid(n_fft)
        self.register_buffer("e1", e1)
        self.register_buffer("e2", e2)

    def _compute_iir_params(self, x1: torch.Tensor):
        z = self.controller(x1)
        out = self.iir_head(z)
        idx = 0
        m4 = self.n_main * 4
        d_main_u = out[:, idx : idx + self.n_main * 2].view(-1, self.n_main, 2); idx += self.n_main * 2
        d_main_v = out[:, idx : idx + self.n_main * 2].view(-1, self.n_main, 2); idx += self.n_main * 2
        d_main_g = out[:, idx]; idx += 1

        d_bank_u = out[:, idx : idx + self.n_bands * 2].view(-1, self.n_bands, 2); idx += self.n_bands * 2
        d_bank_v = out[:, idx : idx + self.n_bands * 2].view(-1, self.n_bands, 2); idx += self.n_bands * 2
        d_bank_g = out[:, idx : idx + self.n_bands]

        mb1, mb2, ma1, ma2 = schur_cohn_to_biquad(
            self.main_u.unsqueeze(0) + d_main_u,
            self.main_v.unsqueeze(0) + d_main_v,
            r_max=self.r_max,
        )
        mg = F.softplus(self.main_g + d_main_g) + 1e-4

        bb1, bb2, ba1, ba2 = schur_cohn_to_biquad(
            self.bank_u.unsqueeze(0) + d_bank_u,
            self.bank_v.unsqueeze(0) + d_bank_v,
            r_max=self.r_max,
        )
        bg = F.softplus(self.bank_g.unsqueeze(0) + d_bank_g) + 1e-4
        return z, (mb1, mb2, ma1, ma2, mg), (bb1, bb2, ba1, ba2, bg)

    def forward(self, x: torch.Tensor, return_internals: bool = False):
        # x: (B, 1, L) - keep Stage 1 & Stage 2 FFT filtering strictly float32
        with torch.amp.autocast("cuda", enabled=False):
            x1 = x.float().squeeze(1)
            B, L = x1.shape
            z, main_p, bank_p = self._compute_iir_params(x1)
            mb1, mb2, ma1, ma2, mg = main_p
            bb1, bb2, ba1, ba2, bg = bank_p

            x_pad = sym_periodic_pad_1d(x1, self.pad)
            X = torch.fft.rfft(x_pad, n=self.n_fft, dim=-1)

            Hm = biquad_freqz(mb1, mb2, ma1, ma2, self.e1, self.e2)
            if self.zero_phase:
                H_main = torch.prod(Hm.real.square() + Hm.imag.square(), dim=-2) * mg.unsqueeze(-1)
            else:
                H_main = torch.prod(Hm, dim=-2) * mg.unsqueeze(-1)
            y0 = torch.fft.irfft(X * H_main, n=self.n_fft, dim=-1)[..., self.pad : self.pad + L]

            Hb = biquad_freqz(bb1, bb2, ba1, ba2, self.e1, self.e2)
            if self.zero_phase:
                H_bank = (Hb.real.square() + Hb.imag.square()) * bg.unsqueeze(-1)
            else:
                H_bank = Hb * bg.unsqueeze(-1)
            U = torch.fft.irfft(X.unsqueeze(1) * H_bank, n=self.n_fft, dim=-1)[..., self.pad : self.pad + L]
            U = U / (U.std(dim=-1, keepdim=True) + 0.25)

        # Stage 3 runs cleanly under bfloat16 AMP when enabled
        feat = torch.cat([y0.unsqueeze(1), (x1 - y0).unsqueeze(1), U], dim=1)
        h = self.in_proj(feat)
        gamma = 1.0 + self.cond_scale(z).unsqueeze(-1)
        beta = self.cond_shift(z).unsqueeze(-1)
        h = gamma * h + beta
        for blk in self.blocks:
            h = blk(h)

        gates = torch.tanh(self.gate_head(h)).float()
        subband_corr = (gates * U).sum(dim=1)
        res = self.res_head(h).float().squeeze(1)
        y_hat = (y0 + subband_corr + res).unsqueeze(1)

        if return_internals:
            return y_hat, {
                "y0": y0,
                "U": U,
                "gates": gates,
                "main_coeffs": (mb1, mb2, ma1, ma2, mg),
                "bank_coeffs": (bb1, bb2, ba1, ba2, bg),
                "H_main": H_main,
                "H_bank": H_bank,
            }
        return y_hat


# =====================================================================
# 6. Ablation: Parameter-Matched Pure-CNN (No Zero-Phase IIR Bank)
# =====================================================================
class MatchedCNN(nn.Module):
    """
    Exact parameter-matched (~25k params) pure-CNN baseline using the same MultiScaleDWBlock
    backbone & SpectralHyperController conditioning, WITHOUT Stage 1 & Stage 2 ZP-IIR layers.
    """
    def __init__(self, hidden_ch: int = 32, n_blocks: int = 5, latent_dim: int = 32):
        super().__init__()
        self.controller = SpectralHyperController(latent_dim=latent_dim)
        self.in_proj = nn.Conv1d(1, hidden_ch, kernel_size=9, padding=4)
        self.cond_scale = nn.Linear(latent_dim, hidden_ch)
        self.cond_shift = nn.Linear(latent_dim, hidden_ch)
        self.blocks = nn.ModuleList([MultiScaleDWBlock(hidden_ch) for _ in range(n_blocks)])
        self.out_proj = nn.Conv1d(hidden_ch, 1, kernel_size=5, padding=2)

    def forward(self, x: torch.Tensor):
        z = self.controller(x.squeeze(1))
        h = self.in_proj(x)
        h = (1.0 + self.cond_scale(z).unsqueeze(-1)) * h + self.cond_shift(z).unsqueeze(-1)
        for blk in self.blocks:
            h = blk(h)
        return x + self.out_proj(h)


# =====================================================================
# 7. Published Baseline: FCN-DAE (Chiang et al., IEEE Access 2019, ~80k)
# =====================================================================
class FCN_DAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, 40, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(40), nn.ELU(),
            nn.Conv1d(40, 20, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(20), nn.ELU(),
            nn.Conv1d(20, 20, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(20), nn.ELU(),
            nn.Conv1d(20, 20, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(20), nn.ELU(),
            nn.Conv1d(20, 40, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(40), nn.ELU(),
            nn.Conv1d(40, 1, kernel_size=16, stride=1, padding=7),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(1, 40, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(40), nn.ELU(),
            nn.ConvTranspose1d(40, 20, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(20), nn.ELU(),
            nn.ConvTranspose1d(20, 20, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(20), nn.ELU(),
            nn.ConvTranspose1d(20, 20, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(20), nn.ELU(),
            nn.ConvTranspose1d(20, 40, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(40), nn.ELU(),
            nn.ConvTranspose1d(40, 1, kernel_size=16, stride=1, padding=7),
        )

    def forward(self, x: torch.Tensor):
        L = x.shape[-1]
        z = self.enc(x)
        y = self.dec(z)
        if y.shape[-1] != L:
            y = F.interpolate(y, size=L, mode="linear", align_corners=False)
        return y


# =====================================================================
# 8. Published Baseline: DRNN (Antczak 2018 / Romero 2021, ~30k params)
# =====================================================================
class DRNN(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=1, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor):
        # x: (B, 1, L) -> (B, L, 1)
        h, _ = self.lstm(x.transpose(1, 2))
        y = self.fc(h).transpose(1, 2)
        return y


# =====================================================================
# 9. Published Baseline: DeepFilter (Romero et al., BSPC 2021, ~170k)
# =====================================================================
class MKLANLBlock(nn.Module):
    """Multi-Kernel Linear And Non-Linear (MKLANL) block from Romero et al. (BSPC 2021)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        kernels = (3, 5, 9, 15, 25, 35)
        # Distribute channels across the 6 multi-scale kernels (linear + ReLU non-linear)
        base_c = out_ch // len(kernels)
        rem = out_ch - base_c * len(kernels)
        self.lin = nn.ModuleList()
        self.nonlin = nn.ModuleList()
        for i, k in enumerate(kernels):
            ci = base_c + (1 if i < rem else 0)
            cl = ci // 2
            cn = ci - cl
            self.lin.append(nn.Conv1d(in_ch, cl, k, padding=k // 2))
            self.nonlin.append(nn.Conv1d(in_ch, cn, k, padding=k // 2))
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        for lc, nc in zip(self.lin, self.nonlin):
            outs.append(lc(x))
            outs.append(F.relu(nc(x)))
        return self.bn(torch.cat(outs, dim=1))


class DeepFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.b1 = MKLANLBlock(1, 64)
        self.b2 = MKLANLBlock(64, 64)
        self.b3 = MKLANLBlock(64, 32)
        self.b4 = MKLANLBlock(32, 32)
        self.b5 = MKLANLBlock(32, 16)
        self.b6 = MKLANLBlock(16, 16)
        self.out = nn.Conv1d(16, 1, kernel_size=9, padding=4)

    def forward(self, x: torch.Tensor):
        h = self.b1(x)
        h = self.b2(h)
        h = self.b3(h)
        h = self.b4(h)
        h = self.b5(h)
        h = self.b6(h)
        return self.out(h)


# =====================================================================
# 10. Strong Baseline: 1D U-Net (~220k params)
# =====================================================================
class UNet1D(nn.Module):
    def __init__(self, base: int = 24):
        super().__init__()
        def conv_blk(ci, co):
            return nn.Sequential(
                nn.Conv1d(ci, co, 7, padding=3), nn.BatchNorm1d(co), nn.GELU(),
                nn.Conv1d(co, co, 7, padding=3), nn.BatchNorm1d(co), nn.GELU(),
            )
        self.e1 = conv_blk(1, base)
        self.e2 = conv_blk(base, base * 2)
        self.e3 = conv_blk(base * 2, base * 4)
        self.bot = conv_blk(base * 4, base * 4)
        self.u3 = nn.ConvTranspose1d(base * 4, base * 4, 4, stride=2, padding=1)
        self.d3 = conv_blk(base * 8, base * 2)
        self.u2 = nn.ConvTranspose1d(base * 2, base * 2, 4, stride=2, padding=1)
        self.d2 = conv_blk(base * 4, base)
        self.u1 = nn.ConvTranspose1d(base, base, 4, stride=2, padding=1)
        self.d1 = conv_blk(base * 2, base)
        self.out = nn.Conv1d(base, 1, 1)

    def forward(self, x: torch.Tensor):
        c1 = self.e1(x)
        c2 = self.e2(F.avg_pool1d(c1, 2))
        c3 = self.e3(F.avg_pool1d(c2, 2))
        b = self.bot(F.avg_pool1d(c3, 2))
        h = self.d3(torch.cat([self.u3(b), c3], dim=1))
        h = self.d2(torch.cat([self.u2(h), c2], dim=1))
        h = self.d1(torch.cat([self.u1(h), c1], dim=1))
        return x + self.out(h)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(4, 1, 512, device=device)
    suite = {
        "Static-ZP-IIR":   StaticDiffIIR(zero_phase=True),
        "Causal-APZ-IIR":  AdaptiveDiffIIR(zero_phase=False),
        "ZP-APZ-IIR":      AdaptiveDiffIIR(zero_phase=True),
        "Causal-APZNet":   ZP_APZNet(zero_phase=False),
        "ZP-APZNet":       ZP_APZNet(zero_phase=True),
        "Matched-CNN":     MatchedCNN(),
        "DRNN":            DRNN(),
        "FCN-DAE":         FCN_DAE(),
        "DeepFilter":      DeepFilter(),
        "UNet-1D":         UNet1D(),
    }
    print(f"Testing all {len(suite)} models on {device}:")
    for name, m in suite.items():
        m = m.to(device)
        y = m(x)
        assert y.shape == x.shape, f"{name} bad shape {y.shape}"
        print(f"  {name:16s} | params = {count_params(m):7,d} | out = {tuple(y.shape)}")
