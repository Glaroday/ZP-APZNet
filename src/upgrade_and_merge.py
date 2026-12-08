"""
Fair architectural upgrade script:
Applies the exact same zero-extra-parameter dilation ladder (d = 1, 2, 4, 8 -> full 512-sample
beat receptive field) equally to Causal-APZNet, Matched-CNN, and ZP-APZNet, AND fixes the
physical-amplitude subband synthesis in ZP-APZNet / Causal-APZNet (feeding normalized U_norm
to Stage 3 features while gating the true physical subband waveforms U in synthesis).

Updates only Causal-APZNet, Matched-CNN, and ZP-APZNet inside results_nv1.json / results_nv2.json
(preserving all already-trained DSP, Static-ZP-IIR, Causal/ZP-APZ-IIR, DRNN, FCN-DAE, DeepFilter,
and UNet-1D baselines identically) and refreshes interpretability & waveform bundles.
"""
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diff_iir import schur_cohn_to_biquad, sym_periodic_pad_1d, biquad_freqz
from models import SpectralHyperController, _make_fft_grid, count_params
from train_eval import (
    DATA_NPZ, RES_DIR, GPUDynamicBatcher, build_fixed_eval_set,
    compute_stratified_metrics, predict_array, benchmark_latency_20s,
    ecg_loss, set_seed, export_interpretability_data, run_classic_dsp,
)


class DilatedMultiScaleDWBlock(nn.Module):
    """Same parameter count as MultiScaleDWBlock, parameterized by base dilation d."""
    def __init__(self, channels: int = 24, d: int = 1):
        super().__init__()
        c_part = channels // 4
        c_rem = channels - 3 * c_part
        self.dw1 = nn.Conv1d(c_part, c_part, kernel_size=3, padding=1 * d, dilation=d, groups=c_part)
        self.dw2 = nn.Conv1d(c_part, c_part, kernel_size=9, padding=4 * d, dilation=d, groups=c_part)
        self.dw3 = nn.Conv1d(c_part, c_part, kernel_size=15, padding=7 * d, dilation=d, groups=c_part)
        self.dw4 = nn.Conv1d(c_rem, c_rem, kernel_size=15, padding=14 * d, dilation=2 * d, groups=c_rem)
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
        a, b = self.pw1(y).chunk(2, dim=1)
        y = a * torch.sigmoid(b)
        return h + self.pw2(y)


class UpgradedZP_APZNet(nn.Module):
    """
    Upgraded ZP-APZNet (~21.9k params):
      - Identical Stage 1 (K=4 adaptive Schur-Cohn ZP-biquads) & Stage 2 (M=8 ZP-subband bank).
      - Stage 3 uses zero-extra-param dilation ladder d=(1, 2, 4, 8) for full-beat (512-sample)
        receptive field.
      - Scale-preserving subband synthesis: normalized U_norm feeds Stage 3 features for stable
        activations, while predicted smooth gates modulate the TRUE physical subbands U directly.
    """
    def __init__(self, n_main: int = 4, n_bands: int = 8, latent_dim: int = 32,
                 hidden_ch: int = 28, dilations=(1, 2, 4, 8),
                 pad: int = 256, n_fft: int = 1024, r_max: float = 0.98,
                 zero_phase: bool = True):
        super().__init__()
        self.n_main = n_main
        self.n_bands = n_bands
        self.pad = pad
        self.n_fft = n_fft
        self.r_max = r_max
        self.zero_phase = zero_phase

        self.controller = SpectralHyperController(latent_dim=latent_dim)

        self.main_u = nn.Parameter(torch.zeros(n_main, 2))
        self.main_v = nn.Parameter(torch.zeros(n_main, 2))
        self.main_g = nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            init_k1 = torch.tensor([-0.94, -0.75, -0.10, 0.55][:n_main])
            init_k2 = torch.tensor([0.82, 0.55, 0.45, 0.55][:n_main])
            self.main_u[:, 0] = torch.atanh(init_k1.clamp(-0.95, 0.95))
            self.main_u[:, 1] = torch.atanh(init_k2.clamp(-0.95, 0.95))
            self.main_v[0, 0] = -1.2
            self.main_v[0, 1] = 1.2

        self.bank_u = nn.Parameter(torch.zeros(n_bands, 2))
        self.bank_v = nn.Parameter(torch.zeros(n_bands, 2))
        self.bank_g = nn.Parameter(torch.zeros(n_bands))
        with torch.no_grad():
            import math
            center_hz = torch.tensor([0.5, 1.5, 3.5, 7.0, 14.0, 25.0, 45.0, 80.0][:n_bands])
            theta = 2.0 * math.pi * center_hz / 360.0
            r_init = torch.tensor([0.92, 0.88, 0.85, 0.82, 0.80, 0.78, 0.75, 0.72][:n_bands])
            a2_init = r_init ** 2
            a1_init = -2.0 * r_init * torch.cos(theta)
            k1_init = (a1_init / (1.0 + a2_init)).clamp(-0.95, 0.95)
            k2_init = (a2_init / (r_max ** 2)).clamp(-0.95, 0.95)
            self.bank_u[:, 0] = torch.atanh(k1_init)
            self.bank_u[:, 1] = torch.atanh(k2_init)
            self.bank_v[:, 1] = -0.6
            self.bank_v[0, 0] = -1.0
            self.bank_v[0, 1] = 1.0

        total_iir_params = (n_main * 4 + 1) + (n_bands * 5)
        self.iir_head = nn.Linear(latent_dim, total_iir_params)
        nn.init.zeros_(self.iir_head.weight)
        nn.init.zeros_(self.iir_head.bias)

        in_ch = 2 + n_bands
        self.in_proj = nn.Conv1d(in_ch, hidden_ch, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([DilatedMultiScaleDWBlock(hidden_ch, d=d) for d in dilations])
        self.cond_scale = nn.Linear(latent_dim, hidden_ch)
        self.cond_shift = nn.Linear(latent_dim, hidden_ch)
        nn.init.zeros_(self.cond_scale.weight); nn.init.zeros_(self.cond_scale.bias)
        nn.init.zeros_(self.cond_shift.weight); nn.init.zeros_(self.cond_shift.bias)

        self.gate_head = nn.Conv1d(hidden_ch, n_bands, kernel_size=5, padding=2)
        self.res_head = nn.Conv1d(hidden_ch, 1, kernel_size=5, padding=2)

        e1, e2 = _make_fft_grid(n_fft)
        self.register_buffer("e1", e1)
        self.register_buffer("e2", e2)

    def _compute_iir_params(self, x1: torch.Tensor):
        z = self.controller(x1)
        out = self.iir_head(z)
        idx = 0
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

    def forward(self, x: torch.Tensor, return_internals: bool = False, return_y0: bool = False):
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
                # Normalize peak band gain softly so raw physical U stays well-conditioned
                H_bank_raw = Hb.real.square() + Hb.imag.square()
                H_bank = (H_bank_raw / (H_bank_raw.amax(dim=-1, keepdim=True) + 1e-3)) * bg.unsqueeze(-1)
            else:
                H_bank = (Hb / (Hb.abs().amax(dim=-1, keepdim=True) + 1e-3)) * bg.unsqueeze(-1)
            U_phys = torch.fft.irfft(X.unsqueeze(1) * H_bank, n=self.n_fft, dim=-1)[..., self.pad : self.pad + L]
            U_feat = U_phys / (U_phys.std(dim=-1, keepdim=True) + 0.25)

        feat = torch.cat([y0.unsqueeze(1), (x1 - y0).unsqueeze(1), U_feat], dim=1)
        h = self.in_proj(feat)
        gamma = 1.0 + self.cond_scale(z).unsqueeze(-1)
        beta = self.cond_shift(z).unsqueeze(-1)
        h = gamma * h + beta
        for blk in self.blocks:
            h = blk(h)

        # Smoothly gate TRUE physical subband waveforms U_phys (scale-preserving!)
        gates = 2.0 * torch.tanh(self.gate_head(h)).float()
        subband_corr = (gates * U_phys).sum(dim=1)
        res = self.res_head(h).float().squeeze(1)
        y_hat = (y0 + subband_corr + res).unsqueeze(1)

        if return_internals:
            return y_hat, {
                "y0": y0, "U": U_phys, "gates": gates,
                "main_coeffs": (mb1, mb2, ma1, ma2, mg),
                "bank_coeffs": (bb1, bb2, ba1, ba2, bg),
                "H_main": H_main, "H_bank": H_bank,
            }
        if return_y0:
            return y_hat, y0.unsqueeze(1)
        return y_hat


class UpgradedMatchedCNN(nn.Module):
    """Exact parameter-matched (~26k) pure-CNN ablation with the EXACT same dilation ladder."""
    def __init__(self, hidden_ch: int = 32, dilations=(1, 2, 4, 8), latent_dim: int = 32):
        super().__init__()
        self.controller = SpectralHyperController(latent_dim=latent_dim)
        self.in_proj = nn.Conv1d(1, hidden_ch, kernel_size=9, padding=4)
        self.cond_scale = nn.Linear(latent_dim, hidden_ch)
        self.cond_shift = nn.Linear(latent_dim, hidden_ch)
        self.blocks = nn.ModuleList([DilatedMultiScaleDWBlock(hidden_ch, d=d) for d in dilations])
        self.out_proj = nn.Conv1d(hidden_ch, 1, kernel_size=5, padding=2)

    def forward(self, x: torch.Tensor):
        z = self.controller(x.squeeze(1))
        h = self.in_proj(x)
        h = (1.0 + self.cond_scale(z).unsqueeze(-1)) * h + self.cond_shift(z).unsqueeze(-1)
        for blk in self.blocks:
            h = blk(h)
        return x + self.out_proj(h)


def train_model(model, name, batcher, val_noisy, val_clean, device, epochs=25, lr=3e-3, seed=42, ckpt_path=None, use_aux=False):
    import time
    set_seed(seed)
    model = model.to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val_ssd = float("inf")
    best_state = None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0; nb = 0
        for xb, yb in batcher.iter_batches():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                if use_aux:
                    pred, y0 = model(xb, return_y0=True)
                    loss = ecg_loss(pred.float(), yb.float()) + 0.20 * ecg_loss(y0.float(), yb.float())
                else:
                    pred = model(xb)
                    loss = ecg_loss(pred.float(), yb.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item()); nb += 1
        sched.step()
        if ep % 5 == 0 or ep == epochs or ep == 1:
            vp = predict_array(model, val_noisy, device)
            vssd = float(np.mean(np.sum((val_clean - vp) ** 2, axis=-1)))
            if vssd < best_val_ssd:
                best_val_ssd = vssd
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{name:14s}] ep {ep:2d}/{epochs} | loss={tr_loss/nb:.4f} | val_SSD={vssd:.3f} (best={best_val_ssd:.3f})", flush=True)
    tr_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    if ckpt_path:
        torch.save(best_state, ckpt_path)
    return model, n_params, tr_sec, best_val_ssd


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    d = np.load(DATA_NPZ)
    X_train, r_train = d["X_train"], d["r_train"]
    X_val, r_val = d["X_val"], d["r_val"]
    X_test, r_test = d["X_test"], d["r_test"]
    noises_tr = {"bw": d["bw_train"], "ma": d["ma_train"], "em": d["em_train"]}
    noises_te = {"bw": d["bw_test"], "ma": d["ma_test"], "em": d["em_test"]}

    for proto in ("nv1", "nv2"):
        print(f"\n================ UPGRADED FAIR ABLATION: {proto.upper()} ================")
        res_path = os.path.join(RES_DIR, f"results_{proto}.json")
        results = json.load(open(res_path, encoding="utf-8"))
        batcher = GPUDynamicBatcher(X_train, noises_tr, protocol=proto, device=device, batch_size=512)
        val_mode = "bw" if proto == "nv1" else "mixed"
        Xv_n, Xv_c, _, _ = build_fixed_eval_set(X_val, r_val, noises_tr, mode=val_mode, seed=1001)
        if proto == "nv1":
            test_suites = {"bw": build_fixed_eval_set(X_test, r_test, noises_te, mode="bw", seed=2026)}
        else:
            test_suites = {
                m: build_fixed_eval_set(X_test, r_test, noises_te, mode=m, seed=2026 + k)
                for k, m in enumerate(("bw", "ma", "em", "mixed"))
            }

        wave_path = os.path.join(RES_DIR, f"{proto}_waveforms.npz")
        wave_dict = dict(np.load(wave_path))

        specs = [
            ("Causal-APZNet", lambda: UpgradedZP_APZNet(zero_phase=False), True),
            ("Matched-CNN",   lambda: UpgradedMatchedCNN(),                False),
            ("ZP-APZNet",     lambda: UpgradedZP_APZNet(zero_phase=True),  True),
        ]
        for name, fn, use_aux in specs:
            ckpt = os.path.join(RES_DIR, "ckpts", f"{proto}_{name}_v2.pt")
            model, n_params, tr_sec, best_val = train_model(
                fn(), name, batcher, Xv_n, Xv_c, device, epochs=25, lr=3e-3, seed=42, ckpt_path=ckpt, use_aux=use_aux
            )
            lat = benchmark_latency_20s(model, device)
            entry = {"params": n_params, "train_sec": round(tr_sec, 1), "best_val_ssd": round(best_val, 4), "latency": lat, "eval": {}}
            for m, (Xn, Xc, al, rl) in test_suites.items():
                pred = predict_array(model, Xn, device)
                entry["eval"][m] = compute_stratified_metrics(Xc, Xn, pred, al, rl)
                if m == val_mode:
                    wave_dict[name] = pred[:200]
            if name == "ZP-APZNet":
                max_p, p_stats = export_interpretability_data(
                    model, test_suites, device, os.path.join(RES_DIR, f"{proto}_interpretability.npz")
                )
                entry["max_pole_test"] = max_p
                entry["pole_stats"] = p_stats
            results["models"][name] = entry
            ov = entry["eval"][val_mode]["overall"]
            print(f"  => {name:14s} ({n_params:7,d}p, GPU={lat['gpu_20s_ms']:.2f}ms) | {val_mode}: SSD={ov['SSD_mean']:.3f}, MAD={ov['MAD_mean']:.3f}, PRD={ov['PRD_mean']:.1f}%, Cos={ov['CosSim_mean']:.4f}, dSNR={ov['SNR_imp_mean']:.2f}dB, QRS={ov['QRS_shift_ms_mean']:.2f}ms", flush=True)

        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        np.savez_compressed(wave_path, **wave_dict)
        print(f"Updated {res_path} and {wave_path}!")


if __name__ == "__main__":
    main()
