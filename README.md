# ZP-APZNet: Stability-Guaranteed Zero-Phase Adaptive Pole-Zero Differentiable IIR Networks for Lightweight ECG Denoising

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)
[![Target Venue](https://img.shields.io/badge/Format-IEEE%20SPL%20(4%2B1%20pages)-00629B.svg)](paper/ZP_APZNet_IEEE_SPL.pdf)

Official PyTorch implementation and reproducible benchmark suite for **ZP-APZNet** (*Qingyuan Li, Glasgow College, UESTC*).

<p align="center">
  <img src="figures/fig1_architecture.png" width="92%" alt="ZP-APZNet Architecture"/>
</p>

## Highlights

1. **Radius-Contracted Schur-Cohn Bijection (Lemma 1):** Smoothly maps unconstrained neural outputs $(u_{k,1}, u_{k,2}) \in \mathbb{R}^2$ onto all real-coefficient biquad denominators $1 + a_{k,1}z^{-1} + a_{k,2}z^{-2}$ whose roots (both complex-conjugate and distinct real poles) strictly satisfy $|p_k| < \rho_{\max} = 0.98$, eliminating real-pole leakage and guaranteeing 100% BIBO stability throughout training and inference (**0 unstable poles** across all held-out test evaluations).
2. **Exact Zero-Phase Differentiable Biquads (`ZP-DiffBiquad`):** Evaluates forward-backward filtering $H_{\mathrm{zp}}(e^{j\omega}) = g\prod_k |H_k(e^{j\omega})|^2 \ge 0$ ($\angle H_{\mathrm{zp}} \equiv 0$) on $C^0$-continuous symmetric-periodic padded frames in $O(N\log N)$ parallel on GPU, matching recursive time-domain `scipy.signal.sosfiltfilt` to **$8.84 \times 10^{-6}$** median relative error.
3. **25.2k-Parameter Adaptive Zero-Phase Subband Architecture:** Couples a spectral-temporal hyper-controller, a primary 4-biquad adaptive zero-phase cascade (guided by Stage-1 auxiliary supervision $\lambda_{\mathrm{aux}}=0.2$), an 8-band zero-phase pole-zero filterbank, and dilated multi-scale depthwise-separable GLU subband gating ($d \in \{1,2,4,8\}$).

## Main Results (Zero-Leakage PhysioNet QTDB + MIT-BIH NSTDB, 14,608 Unseen Test Beats)

Strict **subject-disjoint** (73 train / 18 val / exact 14 Romero & DeScoD-ECG test records) and **noise-half-disjoint** (first half of `bw/ma/em` for train/val, second half strictly for test) evaluation:

| Method | Params | GPU / CPU (ms/20s) | NV1 SSD $\downarrow$ | NV1 PRD (%) $\downarrow$ | NV1 CosSim $\uparrow$ | NV1 $\Delta$SNR (dB) $\uparrow$ | NV1 QRS Shift (ms) $\downarrow$ |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Butterworth-Causal | 0 | -- / -- | 137.949 | 154.07 | 0.4595 | 2.86 | 10.05 |
| Butterworth-ZP (`sosfiltfilt`) | 0 | -- / -- | 62.033 | 87.31 | 0.7601 | 8.87 | 3.48 |
| Static-ZP-IIR (ablation) | 25 | 0.45 / 0.85 | 18.106 | 56.52 | 0.8315 | 11.35 | 3.63 |
| Causal-APZ-IIR (ablation) | 8,878 | 1.00 / 1.71 | 24.460 | 68.29 | 0.7214 | 9.47 | 3.74 |
| ZP-APZ-IIR (Stage 1 only) | 8,878 | 1.22 / 1.90 | 14.480 | 50.62 | 0.8476 | 12.46 | 3.39 |
| DRNN | 25,537 | 0.54 / 6.42 | 18.972 | 57.87 | 0.7989 | 11.11 | 4.27 |
| FCN-DAE | 80,202 | 0.96 / 3.80 | 14.292 | 46.48 | 0.8783 | 12.75 | 5.33 |
| DeepFilter | 117,993 | 3.60 / 36.86 | 8.729 | 38.92 | 0.9116 | 14.60 | 3.56 |
| UNet-1D | 417,817 | 1.47 / 7.42 | 7.772 | 36.09 | 0.9240 | 15.31 | 3.48 |
| Causal-APZNet (ablation) | 25,207 | 3.35 / 10.80 | 7.975 | 35.11 | 0.9268 | 15.64 | **3.35** |
| Matched-CNN (ablation) | 25,021 | 2.02 / 8.30 | 7.792 | 35.46 | 0.9252 | 15.54 | 3.36 |
| **ZP-APZNet (Ours)** | **25,207** | **3.62 / 12.38** | **7.473** | **33.88** | **0.9309** | **16.01** | 3.36 |

### 3-Seed Repeatability (Seeds `42, 123, 2026`) & Statistical Significance

| Protocol / Model | Params | SSD (mean $\pm$ std) $\downarrow$ | PRD (%) $\downarrow$ | CosSim $\uparrow$ | $\Delta$SNR (dB) $\uparrow$ | QRS Shift (ms) $\downarrow$ |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **NV1** `Causal-APZ-IIR` | 8,878 | $24.668 \pm 0.192$ | $68.66 \pm 0.33$ | $0.7217 \pm 0.0003$ | $9.44 \pm 0.03$ | $3.80 \pm 0.05$ |
| **NV1** `ZP-APZ-IIR` | 8,878 | $14.519 \pm 0.051$ | $50.71 \pm 0.12$ | $0.8472 \pm 0.0005$ | $12.44 \pm 0.03$ | $3.40 \pm 0.01$ |
| **NV1** `Causal-APZNet` | 25,207 | $7.849 \pm 0.153$ | $35.12 \pm 0.12$ | $0.9269 \pm 0.0007$ | $15.63 \pm 0.02$ | $3.39 \pm 0.03$ |
| **NV1** `Matched-CNN` | 25,021 | $7.797 \pm 0.316$ | $35.22 \pm 0.70$ | $0.9263 \pm 0.0031$ | $15.61 \pm 0.20$ | $3.33 \pm 0.09$ |
| **NV1** `UNet-1D` (16.6×) | 417,817 | **$7.425 \pm 0.322$** | $35.77 \pm 0.95$ | $0.9261 \pm 0.0034$ | $15.34 \pm 0.24$ | $3.51 \pm 0.04$ |
| **NV1** **`ZP-APZNet` (Ours)** | **25,207** | $7.677 \pm 0.214$ | **$34.47 \pm 0.53$** | **$0.9293 \pm 0.0016$** | **$15.82 \pm 0.17$** | **$3.34 \pm 0.04$** |
| **NV2 Mixed** `Causal-APZNet` | 25,207 | $14.088 \pm 0.139$ | $48.14 \pm 0.04$ | $0.8632 \pm 0.0006$ | $10.88 \pm 0.01$ | $4.30 \pm 0.05$ |
| **NV2 Mixed** `Matched-CNN` | 25,021 | $13.995 \pm 0.578$ | $48.14 \pm 1.05$ | $0.8646 \pm 0.0051$ | $10.88 \pm 0.20$ | $4.30 \pm 0.11$ |
| **NV2 Mixed** **`ZP-APZNet` (Ours)** | **25,207** | $14.055 \pm 0.202$ | **$47.61 \pm 0.28$** | **$0.8663 \pm 0.0013$** | **$10.98 \pm 0.05$** | **$4.30 \pm 0.11$** |

- **Paired Wilcoxon signed-rank tests (14,608 NV1 test beats):** `ZP-APZNet` achieves $p < 10^{-10}$ against `Causal-APZNet` (62.2% beat win rate), `Matched-CNN` (65.1%), `UNet-1D` (66.3%), and `DeepFilter` (80.1%).
- **3-seed empirical stability audit (219,120 held-out evaluations):** **0 unstable poles** ($\max |p| = 0.979705$ on NV1, $0.978537$ on NV2, strictly $< \rho_{\max}=0.98$).

<p align="center">
  <img src="figures/fig2_pole_zero_interp.png" width="88%" alt="z-Plane Pole-Zero Interpretability"/>
</p>

## Repository Structure

```text
├── src/
│   ├── download_data.py      # Download PhysioNet QTDB (105 records) & MIT-BIH NSTDB; build zero-leakage splits
│   ├── diff_iir.py           # Lemma 1 Schur-Cohn mapping, ZP-DiffBiquad, stability & sosfiltfilt unit tests
│   ├── models.py             # Differentiable IIR ablations and published baselines (DRNN, FCN-DAE, DeepFilter, UNet-1D)
│   ├── train_eval.py         # GPU-vectorized NV1 & NV2 training, evaluation, latency & interpretability pipeline
│   ├── upgrade_and_merge.py  # Dilated multi-scale DW-GLU ZP-APZNet, Causal-APZNet, and Matched-CNN fair ablation
│   ├── multiseed_eval.py     # 3-seed (42, 123, 2026) variance & paired Wilcoxon signed-rank significance suite
│   ├── make_figures.py       # Publication-grade vector PDF & 300 DPI PNG figure generator
│   └── print_tables.py       # Console summary tables from JSON metrics
├── figures/                  # Vector PDF & PNG paper figures
├── results/                  # Verified JSON benchmark metrics (NV1, NV2, and multi-seed summaries)
├── paper/                    # IEEE Signal Processing Letters (4+1 page) LaTeX source & compiled PDF
├── requirements.txt
└── LICENSE
```

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Verify Lemma 1 stability (< 0.98) & recursive sosfiltfilt equivalence (~8.84e-6)
python src/diff_iir.py

# 2. Download PhysioNet QTDB & MIT-BIH NSTDB and build strict zero-leakage splits
python src/download_data.py

# 3. Train & evaluate all 13 models on NV1 (BW) and NV2 (BW/MA/EM/Mixed)
python src/train_eval.py --protocol both --epochs 25 --seed 42
python src/upgrade_and_merge.py

# 4. Run 3-seed reproducibility (seeds 42, 123, 2026) & paired Wilcoxon tests
python src/multiseed_eval.py

# 5. Regenerate all 4 IEEE figures
python src/make_figures.py
```

## License & Data Attribution

- Code is released under the [MIT License](LICENSE).
- ECG and noise recordings are fetched directly from [PhysioNet QT Database](https://physionet.org/content/qtdb/) and [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/) under PhysioNet's Open Data Commons Attribution License (ODC-By 1.0); raw recordings are not redistributed in this repository.
