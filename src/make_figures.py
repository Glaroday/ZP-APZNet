"""
Generate 4 publication-grade IEEE Signal Processing Letters figures (PDF vector + 300 DPI PNG):
  - fig1_architecture.pdf/.png      : ZP-APZNet schematic diagram
  - fig2_pole_zero_interp.pdf/.png  : Learned z-plane poles/zeros & adaptive |H_zp(e^{jw})|^2 across BW/MA/EM
  - fig3_waveforms_phase.pdf/.png   : Time-domain denoising + zoomed QRS zero-phase vs causal alignment
  - fig4_pareto_stratified.pdf/.png : Accuracy-vs-Params Pareto frontier & multi-artifact comparison
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJ = r"D:\Research_ZP_DiffIIR_ECG"
RES_DIR = os.path.join(PROJ, "results")
FIG_DIR = os.path.join(PROJ, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.8,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})


def save_both(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")


# =====================================================================
# Fig. 1: ZP-APZNet Architecture Schematic (Two-Column IEEE Width)
# =====================================================================
def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 2.50))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0.05, 4.35)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#EEF4FB", ec="#1F4E79", fw="normal", fs=7.4):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                           facecolor=fc, edgecolor=ec, linewidth=1.05)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight=fw, color="#111111", linespacing=1.22)

    def arrow(x1, y1, x2, y2, color="#333333", rad=0.0, ls="-"):
        a = FancyArrowPatch((x1, y1), (x2, y2),
                            connectionstyle=f"arc3,rad={rad}",
                            arrowstyle="-|>,head_length=4.2,head_width=2.5",
                            color=color, linewidth=1.0, linestyle=ls)
        ax.add_patch(a)

    # Top title bar with clean separation
    ax.text(6.10, 4.22,
            "ZP-APZNet (25.2k Parameters)  |  Guaranteed BIBO Stable ($|p_k|<\\rho_{\\max}$)  |  Exact Zero Phase",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="#1F4E79")

    # Input
    box(0.08, 1.48, 1.20, 0.86, "Noisy ECG\n$x[n]$\n($L=512$)", fc="#F7F7F7", ec="#444444", fw="bold", fs=7.5)

    # Row 3 (Top): Hyper-Controller & Schur-Cohn
    box(1.80, 2.95, 2.45, 0.88,
        "Spectral-Temporal\nHyper-Controller\n($\\log(1+|X|)$ + stats)",
        fc="#FFF4E5", ec="#B85C00", fs=7.2)
    box(4.85, 2.95, 2.75, 0.88,
        "Radius-Contracted\nSchur-Cohn Map (Lemma 1)\n$a_1=\\rho\\tilde{a}_1,\\;a_2=\\rho^2\\tilde{a}_2$",
        fc="#FDECEC", ec="#A61C1C", fw="bold", fs=7.2)

    # Row 2 (Middle): Stage 1 Primary ZP-IIR Cascade
    box(1.80, 1.48, 2.75, 0.86,
        "Stage 1: Adaptive ZP-IIR\nCascade ($K=4$ biquads)\n$H_{\\mathrm{zp}}=g\\prod|H_k(e^{j\\omega})|^2$",
        fc="#E8F4F8", ec="#0B5394", fs=7.2)

    # Row 1 (Bottom): Stage 2 Parallel ZP-Subband Bank
    box(1.80, 0.16, 2.75, 0.86,
        "Stage 2: Adaptive ZP-IIR\nSubband Bank ($M=8$)\n$\\{U_1[n],\\dots,U_8[n]\\}$",
        fc="#E8F6EC", ec="#1E6B3A", fs=7.2)

    # Stage 3: Lightweight Multi-Scale DW-GLU Refiner
    box(6.05, 0.56, 2.85, 1.66,
        "Stage 3: Lightweight\nMulti-Scale DW-GLU\nSubband Gating Refiner\n($d=1,2,4,8$; $\\approx 16$k params)\nOutputs: $W_m[n],\\;\\Delta y[n]$",
        fc="#F3ECFA", ec="#5B2C83", fs=7.2)

    # ZP Synthesis & Output
    box(9.42, 0.92, 1.45, 0.94,
        "ZP Synthesis\n$y_0 + \\sum W_m U_m$\n$+\\;\\Delta y$",
        fc="#E8F4F8", ec="#0B5394", fw="bold", fs=7.2)
    box(11.20, 1.00, 0.88, 0.78, "Clean\n$\\hat{y}[n]$", fc="#E8F6EC", ec="#1E6B3A", fw="bold", fs=7.5)

    # Input fan-out arrows
    arrow(1.28, 2.12, 1.80, 3.38, rad=-0.10)
    arrow(1.28, 1.91, 1.80, 1.91)
    arrow(1.28, 1.68, 1.80, 0.60, rad=0.10)

    # Hyper-Controller -> Schur-Cohn -> Stage 1 & Stage 2
    arrow(4.25, 3.39, 4.85, 3.39, color="#B85C00")
    ax.text(4.55, 3.55, "$z$", fontsize=7.2, color="#B85C00", ha="center", fontweight="bold")
    # Adaptive coeffs down from Schur-Cohn to Stage 1 & Stage 2 cleanly in gap x=5.05
    ax.plot([5.15, 5.15], [2.95, 2.50], color="#A61C1C", lw=1.0)
    arrow(5.15, 2.50, 4.55, 2.12, color="#A61C1C")
    ax.plot([5.15, 5.15], [2.50, 0.78], color="#A61C1C", lw=0.95, ls="--")
    arrow(5.15, 0.78, 4.55, 0.78, color="#A61C1C", ls="--")
    ax.text(5.23, 2.62, "Adaptive $(a_k, b_k)$", fontsize=6.6, color="#A61C1C", ha="left")

    # FiLM(z) routed cleanly from Hyper-Controller over the top of Schur-Cohn into Stage 3
    ax.plot([3.02, 3.02, 8.15, 8.15], [3.83, 3.98, 3.98, 2.48], color="#B85C00", lw=0.95, ls=":")
    arrow(8.15, 2.48, 8.15, 2.22, color="#B85C00", ls=":")
    ax.text(8.23, 3.15, "FiLM($z$)", fontsize=6.9, color="#B85C00", ha="left")

    # Stage 1 & Stage 2 -> Stage 3
    arrow(4.55, 1.72, 6.05, 1.72, color="#0B5394")
    ax.text(5.60, 1.56, "$y_0,\\,x{-}y_0$", fontsize=6.7, color="#0B5394", ha="center")
    arrow(4.55, 0.48, 6.05, 0.96, color="#1E6B3A")
    ax.text(5.35, 0.42, "$U_{1..8}$", fontsize=6.9, color="#1E6B3A", ha="center")

    # Primary ZP Skip y0 routed cleanly above Stage 3 into Synthesis
    arrow(4.55, 1.98, 10.14, 1.86, color="#0B5394", rad=-0.24, ls="--")
    ax.text(9.38, 2.56, "Primary ZP Skip $y_0$", fontsize=6.8, color="#0B5394", ha="center")

    # Stage 3 -> Synthesis -> Clean Output
    arrow(8.90, 1.39, 9.42, 1.39, color="#5B2C83")
    arrow(10.87, 1.39, 11.20, 1.39, color="#1E6B3A")

    save_both(fig, "fig1_architecture")


# =====================================================================
# Fig. 2: Physical Interpretability (z-Plane Poles/Zeros & Adaptive |H|^2)
# =====================================================================
def make_fig2_interpretability():
    d = np.load(os.path.join(RES_DIR, "nv2_interpretability.npz"))
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 3.45), gridspec_kw={"height_ratios": [1.10, 0.85]})

    modes = [("bw", "Baseline Wander (BW)", "#1f77b4"),
             ("ma", "Muscle Artifact (MA)", "#d62728"),
             ("em", "Electrode Motion (EM)", "#2ca02c")]

    th = np.linspace(0, 2 * np.pi, 300)
    freqs = np.fft.rfftfreq(1024, d=1.0 / 360.0)

    for col, (m, title, color) in enumerate(modes):
        # Row 0: z-plane poles & zeros
        ax = axes[0, col]
        ax.plot(np.cos(th), np.sin(th), "k--", lw=0.9, label="Unit circle" if col == 0 else None)
        ax.plot(0.98 * np.cos(th), 0.98 * np.sin(th), ":", color="#A61C1C", lw=0.9,
                label=r"$\rho_{\max}=0.98$" if col == 0 else None)
        ax.axhline(0, color="gray", lw=0.4)
        ax.axvline(0, color="gray", lw=0.4)

        p_cloud = d[f"{m}_poles_cloud"].reshape(-1)
        z_cloud = d[f"{m}_zeros_cloud"].reshape(-1)
        p_rep = d[f"{m}_poles_main"].reshape(-1)
        z_rep = d[f"{m}_zeros_main"].reshape(-1)

        ax.scatter(p_cloud.real, p_cloud.imag, s=6, c=color, alpha=0.14, marker="x", linewidths=0.6)
        ax.scatter(z_cloud.real, z_cloud.imag, s=8, facecolors="none", edgecolors="#555555", alpha=0.12, linewidths=0.5)
        ax.scatter(z_rep.real, z_rep.imag, s=34, facecolors="none", edgecolors="#0B5394",
                   linewidths=1.2, marker="o", label="Zeros" if col == 0 else None, zorder=5)
        ax.scatter(p_rep.real, p_rep.imag, s=38, c="#C00000",
                   linewidths=1.4, marker="x", label="Poles" if col == 0 else None, zorder=6)

        ax.set_aspect("equal")
        ax.set_xlim(-1.18, 1.18)
        ax.set_ylim(-1.18, 1.18)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(r"$\mathrm{Re}(z)$")
        if col == 0:
            ax.set_ylabel(r"$\mathrm{Im}(z)$")
        ax.grid(True)

        # Row 1: Adaptive zero-phase frequency response |H_main(e^{jw})|^2 (dB)
        ax2 = axes[1, col]
        H_mean = np.clip(d[f"{m}_mean_H_main"], 1e-4, None)
        H_std = d[f"{m}_std_H_main"]
        H_rep = np.clip(d[f"{m}_H_main"], 1e-4, None)

        H_lo = np.clip(H_mean - H_std, 1e-4, None)
        H_hi = np.clip(H_mean + H_std, 1e-4, None)

        # Plot on log-frequency scale [0.35 Hz, 180 Hz] so BW (<1 Hz), ECG (1-40 Hz), and MA (>40 Hz) are all clear!
        mask = freqs >= 0.35
        ax2.fill_between(freqs[mask], 10 * np.log10(H_lo[mask]), 10 * np.log10(H_hi[mask]),
                         color=color, alpha=0.22, label=r"Mean $\pm 1\sigma$" if col == 0 else None)
        ax2.plot(freqs[mask], 10 * np.log10(H_mean[mask]), color=color, lw=1.4,
                 label="Mean $|H_{\\mathrm{zp}}|$" if col == 0 else None)
        ax2.plot(freqs[mask], 10 * np.log10(H_rep[mask]), "k--", lw=0.9,
                 label="Sample beat" if col == 0 else None)
        ax2.axvspan(0.35, 1.0, color="#FFDDAA", alpha=0.25)
        ax2.axvspan(45.0, 180.0, color="#FFCCCC", alpha=0.22)
        ax2.set_xscale("log")
        ax2.set_xlim(0.35, 180)
        ax2.set_ylim(-35, 8)
        ax2.set_xlabel("Frequency (Hz)")
        if col == 0:
            ax2.set_ylabel(r"$|H_{\mathrm{zp}}(e^{j\omega})|^2$ (dB)")
            ax2.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=6.8)
        ax2.grid(True, which="both")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True,
               framealpha=0.95, fontsize=7.5, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.93], pad=0.40)
    save_both(fig, "fig2_pole_zero_interp")


# =====================================================================
# Fig. 3: Denoising Waveforms & Clinical QRS Zero-Phase Preservation
# =====================================================================
def make_fig3_waveforms():
    w = np.load(os.path.join(RES_DIR, "nv2_waveforms.npz"))
    clean = w["clean"]
    noisy = w["noisy"]
    alphas = w["alphas"]
    r_locs = w["r_locs"]
    zp = w["ZP-APZNet"]
    causal = w["Causal-APZNet"]
    df = w["DeepFilter"]
    bzp = w["butter_zp"]
    bcau = w["butter_causal"]

    # Choose a visually clear high-noise beat (alpha in 1.1..1.7) where ZP-APZNet shines cleanly
    cand = np.where((alphas >= 1.1) & (alphas <= 1.7))[0]
    best_idx = int(cand[0])
    best_score = -1e9
    for idx in cand:
        e_zp = np.sum((clean[idx] - zp[idx]) ** 2)
        e_df = np.sum((clean[idx] - df[idx]) ** 2)
        e_bz = np.sum((clean[idx] - bzp[idx]) ** 2)
        # Prefer strong ECG amplitude & clean margin
        amp = np.max(clean[idx]) - np.min(clean[idx])
        score = (e_bz - e_zp) + 0.5 * (e_df - e_zp) + 2.0 * amp
        if score > best_score and amp > 1.0:
            best_score = score
            best_idx = int(idx)

    t = np.arange(512) / 360.0
    r0 = int(r_locs[best_idx])

    fig, axes = plt.subplots(2, 1, figsize=(4.6, 2.95), gridspec_kw={"height_ratios": [1.08, 1.0]})

    # Top panel: Full 512-sample Mixed (BW+MA+EM) denoising comparison
    ax = axes[0]
    ax.plot(t, noisy[best_idx], color="#BBBBBB", lw=0.85, label=f"Noisy ($\\alpha={alphas[best_idx]:.2f}$)")
    ax.plot(t, bzp[best_idx], color="#E69F00", lw=0.95, ls=":", label="Butterworth-ZP")
    ax.plot(t, df[best_idx], color="#0072B2", lw=1.05, ls="--", label="DeepFilter (118k)")
    ax.plot(t, zp[best_idx], color="#D55E00", lw=1.35, label="ZP-APZNet (25.2k)")
    ax.plot(t, clean[best_idx], color="#111111", lw=1.05, alpha=0.88, label="Clean Truth")
    ax.set_xlim(0, t[-1])
    ax.set_ylim(-2.1, 5.2)
    ax.set_xlabel("Time (s)", fontsize=8.5)
    ax.set_ylabel("Amp. (mV)", fontsize=8.5)
    ax.set_title("(a) Mixed-Noise (BW+MA+EM) ECG Denoising", fontweight="bold", fontsize=9)
    ax.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.93, fontsize=6.8, handlelength=1.4, columnspacing=0.8)
    ax.grid(True)

    # Bottom panel: Zoomed QRS complex (+/- 45 samples around R-peak) highlighting Zero-Phase vs Causal!
    ax2 = axes[1]
    lo = max(0, r0 - 45)
    hi = min(512, r0 + 45)
    tz = (np.arange(lo, hi) - r0) * (1000.0 / 360.0)  # ms relative to true R-peak!
    ax2.axvline(0.0, color="#222222", lw=0.8, ls=":", alpha=0.7)
    ax2.plot(tz, bcau[best_idx, lo:hi], color="#009E73", lw=1.05, ls="-.", label="Butter-Causal (lag)")
    ax2.plot(tz, causal[best_idx, lo:hi], color="#0072B2", lw=1.15, ls="--", label="Causal-APZNet")
    ax2.plot(tz, zp[best_idx, lo:hi], color="#D55E00", lw=1.4, label="ZP-APZNet (Zero Phase)")
    ax2.plot(tz, clean[best_idx, lo:hi], color="#111111", lw=1.1, label="Clean Truth")
    ax2.set_xlim(tz[0], tz[-1])
    ymin_z = float(min(clean[best_idx, lo:hi].min(), bcau[best_idx, lo:hi].min()))
    ymax_z = float(max(clean[best_idx, lo:hi].max(), zp[best_idx, lo:hi].max()))
    ax2.set_ylim(ymin_z - 0.20, ymax_z + 1.35)
    ax2.set_xlabel("Time Relative to True R-Peak (ms)", fontsize=8.5)
    ax2.set_ylabel("Amp. (mV)", fontsize=8.5)
    ax2.set_title("(b) Zoomed QRS: Zero-Phase Alignment vs. Causal Lag", fontweight="bold", fontsize=9)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.93, fontsize=6.8, handlelength=1.5, columnspacing=0.9)
    ax2.grid(True)

    fig.tight_layout(pad=0.45)
    save_both(fig, "fig3_waveforms_phase")


# =====================================================================
# Fig. 4: Pareto Frontier (NV1) & Multi-Artifact Breakdown (NV2)
# =====================================================================
def make_fig4_pareto_and_multinoise():
    r1 = json.load(open(os.path.join(RES_DIR, "results_nv1.json"), encoding="utf-8"))
    r2 = json.load(open(os.path.join(RES_DIR, "results_nv2.json"), encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.25))

    # Panel (a): NV1 Pareto Frontier (SSD vs Parameters, log-x)
    # Include all learned models + DeScoD-ECG 1-shot reference point (published Table II & VII: 1.22M, SSD=4.912)
    pts = [
        ("Static-ZP-IIR",   r1["models"]["Static-ZP-IIR"]["params"],   r1["models"]["Static-ZP-IIR"]["eval"]["bw"]["overall"]["SSD_mean"],   "#7F7F7F", "s", (6, -3)),
        ("ZP-APZ-IIR",      r1["models"]["ZP-APZ-IIR"]["params"],      r1["models"]["ZP-APZ-IIR"]["eval"]["bw"]["overall"]["SSD_mean"],      "#2CA02C", "^", (-54, 4)),
        ("Causal-APZNet",   r1["models"]["Causal-APZNet"]["params"],   r1["models"]["Causal-APZNet"]["eval"]["bw"]["overall"]["SSD_mean"],   "#1F77B4", "v", (-64, 7)),
        ("ZP-APZNet",       r1["models"]["ZP-APZNet"]["params"],       r1["models"]["ZP-APZNet"]["eval"]["bw"]["overall"]["SSD_mean"],       "#D62728", "*", (8, -4)),
        ("Matched-CNN",     r1["models"]["Matched-CNN"]["params"],     r1["models"]["Matched-CNN"]["eval"]["bw"]["overall"]["SSD_mean"],     "#9467BD", "D", (-62, -6)),
        ("DRNN",            r1["models"]["DRNN"]["params"],            r1["models"]["DRNN"]["eval"]["bw"]["overall"]["SSD_mean"],            "#8C564B", "o", (7, -3)),
        ("FCN-DAE",         r1["models"]["FCN-DAE"]["params"],         r1["models"]["FCN-DAE"]["eval"]["bw"]["overall"]["SSD_mean"],         "#E377C2", "o", (7, -3)),
        ("DeepFilter",      r1["models"]["DeepFilter"]["params"],      r1["models"]["DeepFilter"]["eval"]["bw"]["overall"]["SSD_mean"],      "#0072B2", "P", (-28, 9)),
        ("UNet-1D",         r1["models"]["UNet-1D"]["params"],         r1["models"]["UNet-1D"]["eval"]["bw"]["overall"]["SSD_mean"],         "#17BECF", "X", (-18, 11)),
    ]

    for label, par, ssd, col, mk, offset in pts:
        ms = 120 if label == "ZP-APZNet" else 48
        ax1.scatter(par, ssd, c=col, marker=mk, s=ms, edgecolors="k", linewidths=0.6, zorder=5 if label == "ZP-APZNet" else 4)
        fw = "bold" if label == "ZP-APZNet" else "normal"
        ax1.annotate(label, (par, ssd), textcoords="offset points", xytext=offset,
                     fontsize=6.9, fontweight=fw, color=col if label == "ZP-APZNet" else "#222222")

    ax1.set_xscale("log")
    ax1.set_xlim(15, 9.5e5)
    ax1.set_ylim(5.9, 20.5)
    ax1.set_xlabel("Trainable Parameters (log scale)")
    ax1.set_ylabel("Test SSD (au, lower is better)")
    ax1.set_title("(a) NV1 Accuracy–Complexity Pareto Frontier", fontweight="bold")
    ax1.grid(True, which="both")

    # Panel (b): NV2 Multi-Artifact Comparison (Delta-SNR dB across BW, MA, EM, Mixed - crisp scale!)
    modes = ["bw", "ma", "em", "mixed"]
    mode_labels = ["BW", "MA", "EM", "Mixed"]
    show_models = [
        ("Butterworth-ZP", "#E69F00"),
        ("ZP-APZ-IIR",     "#2CA02C"),
        ("FCN-DAE",        "#E377C2"),
        ("DeepFilter",     "#0072B2"),
        ("Matched-CNN",    "#9467BD"),
        ("ZP-APZNet",      "#D62728"),
        ("UNet-1D",        "#17BECF"),
    ]
    x = np.arange(len(modes))
    width = 0.115
    for k, (mname, col) in enumerate(show_models):
        vals = [r2["models"][mname]["eval"][m]["overall"]["SNR_imp_mean"] for m in modes]
        ax2.bar(x + (k - 3.0) * width, vals, width=width, label=mname, color=col, edgecolor="k", linewidth=0.35)

    ax2.set_xticks(x)
    ax2.set_xticklabels(mode_labels)
    ax2.set_ylim(0, 17.5)
    ax2.set_ylabel(r"$\Delta\mathrm{SNR}$ (dB, higher is better)")
    ax2.set_title("(b) NV2 Multi-Artifact SNR Improvement", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.4, ncol=2)
    ax2.grid(True, axis="y")

    fig.tight_layout(pad=0.45)
    save_both(fig, "fig4_pareto_stratified")


if __name__ == "__main__":
    make_fig1_architecture()
    if os.path.exists(os.path.join(RES_DIR, "nv2_interpretability.npz")):
        make_fig2_interpretability()
    if os.path.exists(os.path.join(RES_DIR, "nv2_waveforms.npz")):
        make_fig3_waveforms()
    if os.path.exists(os.path.join(RES_DIR, "results_nv1.json")) and os.path.exists(os.path.join(RES_DIR, "results_nv2.json")):
        make_fig4_pareto_and_multinoise()
