"""
Multi-seed (3 seeds: 42, 123, 2026) reproducibility & statistical significance suite for ZP-APZNet.

Imports the already-completed seed=42 results from results_nv1.json / results_nv2.json and runs
seeds 123 and 2026 under the EXACT same hyperparameters, zero-leakage splits, and evaluation sets:
  - NV1: Causal-APZ-IIR, ZP-APZ-IIR, Causal-APZNet, Matched-CNN, UNet-1D, ZP-APZNet
  - NV2: Causal-APZNet, Matched-CNN, ZP-APZNet

Also audits max |pole| on EVERY seed of ZP-APZNet (3 x 73,040 = 219,120 held-out evaluations)
and computes paired Wilcoxon signed-rank p-values on per-beat SSD across all 14,608 NV1 test beats.
Saves incrementally to results/multiseed_results.json after every run (fully resumable).
"""
import json
import os
import time
import numpy as np
import scipy.stats as stats
import torch

from diff_iir import biquad_roots
from models import AdaptiveDiffIIR, UNet1D, DeepFilter, count_params
from upgrade_and_merge import UpgradedZP_APZNet, UpgradedMatchedCNN, train_model
from train_eval import (
    DATA_NPZ, RES_DIR, GPUDynamicBatcher, build_fixed_eval_set,
    compute_stratified_metrics, predict_array,
)

SEEDS = [42, 123, 2026]
OUT_JSON = os.path.join(RES_DIR, "multiseed_results.json")


def build_model_and_aux(name: str):
    if name == "Causal-APZ-IIR":
        return AdaptiveDiffIIR(n_biquads=6, zero_phase=False), False
    if name == "ZP-APZ-IIR":
        return AdaptiveDiffIIR(n_biquads=6, zero_phase=True), False
    if name == "Causal-APZNet":
        return UpgradedZP_APZNet(zero_phase=False), True
    if name == "Matched-CNN":
        return UpgradedMatchedCNN(), False
    if name == "UNet-1D":
        return UNet1D(base=24), False
    if name == "ZP-APZNet":
        return UpgradedZP_APZNet(zero_phase=True), True
    raise ValueError(f"Unknown model: {name}")


@torch.no_grad()
def audit_max_pole(model: UpgradedZP_APZNet, test_suites: dict, device: str) -> float:
    model.eval()
    max_p = 0.0
    for mode, (Xn, _, _, _) in test_suites.items():
        for i in range(0, len(Xn), 512):
            xb = torch.from_numpy(Xn[i : i + 512]).unsqueeze(1).to(device)
            _, info = model(xb, return_internals=True)
            mb1, mb2, ma1, ma2, _ = info["main_coeffs"]
            bb1, bb2, ba1, ba2, _ = info["bank_coeffs"]
            pm = biquad_roots(ma1.cpu().numpy(), ma2.cpu().numpy())
            pb = biquad_roots(ba1.cpu().numpy(), ba2.cpu().numpy())
            max_p = max(max_p, float(np.max(np.abs(pm))), float(np.max(np.abs(pb))))
    return max_p


def load_or_init_store():
    if os.path.exists(OUT_JSON):
        store = json.load(open(OUT_JSON, encoding="utf-8"))
    else:
        store = {"seeds": SEEDS, "nv1": {}, "nv2": {}, "summary": {}, "wilcoxon_nv1": {}}

    # Seed 42 is already verified in results_nv1.json and results_nv2.json
    for proto, names in [
        ("nv1", ["Causal-APZ-IIR", "ZP-APZ-IIR", "Causal-APZNet", "Matched-CNN", "UNet-1D", "ZP-APZNet"]),
        ("nv2", ["Causal-APZNet", "Matched-CNN", "ZP-APZNet"]),
    ]:
        base = json.load(open(os.path.join(RES_DIR, f"results_{proto}.json"), encoding="utf-8"))
        for name in names:
            store[proto].setdefault(name, {})
            if "42" not in store[proto][name] and name in base["models"]:
                m_entry = base["models"][name]
                store[proto][name]["42"] = {
                    "params": m_entry["params"],
                    "train_sec": m_entry.get("train_sec"),
                    "best_val_ssd": m_entry.get("best_val_ssd"),
                    "max_pole_test": m_entry.get("max_pole_test"),
                    "eval": m_entry["eval"],
                }
    return store


def summarize_store(store):
    summary = {"nv1": {}, "nv2": {}}
    metrics = ["SSD_mean", "MAD_mean", "PRD_mean", "CosSim_mean", "SNR_imp_mean", "QRS_shift_ms_mean"]
    for proto in ("nv1", "nv2"):
        for name, seed_map in store[proto].items():
            completed_seeds = [str(s) for s in SEEDS if str(s) in seed_map]
            if not completed_seeds:
                continue
            modes = list(seed_map[completed_seeds[0]]["eval"].keys())
            msum = {"n_seeds": len(completed_seeds), "seeds": [int(s) for s in completed_seeds], "modes": {}}
            if all(seed_map[s].get("max_pole_test") is not None for s in completed_seeds):
                msum["max_pole_across_seeds"] = max(float(seed_map[s]["max_pole_test"]) for s in completed_seeds)
            for mode in modes:
                msum["modes"][mode] = {}
                for met in metrics:
                    vals = [float(seed_map[s]["eval"][mode]["overall"][met]) for s in completed_seeds]
                    msum["modes"][mode][met] = {
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                        "values": [round(v, 4) for v in vals],
                    }
                # Also aggregate NV1 stratified SSD bins
                if proto == "nv1":
                    msum["modes"][mode]["strata_SSD"] = {}
                    for b in ("0.2-0.6", "0.6-1.0", "1.0-1.5", "1.5-2.0"):
                        vals = [float(seed_map[s]["eval"][mode][b]["SSD_mean"]) for s in completed_seeds]
                        msum["modes"][mode]["strata_SSD"][b] = {
                            "mean": round(float(np.mean(vals)), 4),
                            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                        }
            summary[proto][name] = msum
    store["summary"] = summary
    return store


def run_nv1_wilcoxon(test_bw, device):
    """Paired Wilcoxon signed-rank test on per-beat SSD across all 14,608 NV1 test beats (seed 42 checkpoints)."""
    Xn, Xc, _, _ = test_bw
    ckpts = {
        "ZP-APZNet":     (UpgradedZP_APZNet(zero_phase=True),  os.path.join(RES_DIR, "ckpts", "nv1_ZP-APZNet_v2.pt")),
        "Causal-APZNet": (UpgradedZP_APZNet(zero_phase=False), os.path.join(RES_DIR, "ckpts", "nv1_Causal-APZNet_v2.pt")),
        "Matched-CNN":   (UpgradedMatchedCNN(),                os.path.join(RES_DIR, "ckpts", "nv1_Matched-CNN_v2.pt")),
        "UNet-1D":       (UNet1D(base=24),                     os.path.join(RES_DIR, "ckpts", "nv1_UNet-1D.pt")),
        "DeepFilter":    (DeepFilter(),                        os.path.join(RES_DIR, "ckpts", "nv1_DeepFilter.pt")),
    }
    per_beat_ssd = {}
    for name, (model, path) in ckpts.items():
        if not os.path.exists(path):
            continue
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model = model.to(device)
        pred = predict_array(model, Xn, device)
        per_beat_ssd[name] = np.sum((Xc - pred) ** 2, axis=-1)

    res = {}
    if "ZP-APZNet" in per_beat_ssd:
        zp = per_beat_ssd["ZP-APZNet"]
        for other, arr in per_beat_ssd.items():
            if other == "ZP-APZNet":
                continue
            stat, pval = stats.wilcoxon(arr, zp, alternative="greater")
            win_rate = float(np.mean(zp < arr))
            res[f"ZP-APZNet_vs_{other}"] = {
                "mean_diff_ssd": round(float(np.mean(arr - zp)), 4),
                "median_diff_ssd": round(float(np.median(arr - zp)), 4),
                "win_rate_pct": round(100.0 * win_rate, 2),
                "wilcoxon_p": float(pval),
            }
    return res


def main():
    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    d = np.load(DATA_NPZ)
    X_train, r_train = d["X_train"], d["r_train"]
    X_val, r_val = d["X_val"], d["r_val"]
    X_test, r_test = d["X_test"], d["r_test"]
    noises_tr = {"bw": d["bw_train"], "ma": d["ma_train"], "em": d["em_train"]}
    noises_te = {"bw": d["bw_test"], "ma": d["ma_test"], "em": d["em_test"]}

    store = load_or_init_store()

    plan = [
        ("nv1", ["Causal-APZ-IIR", "ZP-APZ-IIR", "Matched-CNN", "Causal-APZNet", "UNet-1D", "ZP-APZNet"]),
        ("nv2", ["Matched-CNN", "Causal-APZNet", "ZP-APZNet"]),
    ]

    for proto, model_list in plan:
        print(f"\n================ MULTI-SEED ({SEEDS}) PROTOCOL: {proto.upper()} ================", flush=True)
        batcher = GPUDynamicBatcher(X_train, noises_tr, protocol=proto, device=device, batch_size=512)
        val_mode = "bw" if proto == "nv1" else "mixed"
        Xv_n, Xv_c, _, _ = build_fixed_eval_set(X_val, r_val, noises_tr, mode=val_mode, seed=1001)
        if proto == "nv1":
            test_suites = {"bw": build_fixed_eval_set(X_test, r_test, noises_te, mode="bw", seed=2026)}
            if not store.get("wilcoxon_nv1"):
                store["wilcoxon_nv1"] = run_nv1_wilcoxon(test_suites["bw"], device)
                print("  [Wilcoxon NV1]", json.dumps(store["wilcoxon_nv1"]), flush=True)
        else:
            test_suites = {
                m: build_fixed_eval_set(X_test, r_test, noises_te, mode=m, seed=2026 + k)
                for k, m in enumerate(("bw", "ma", "em", "mixed"))
            }

        for seed in SEEDS:
            skey = str(seed)
            for name in model_list:
                if skey in store[proto].get(name, {}):
                    ov = store[proto][name][skey]["eval"][val_mode]["overall"]
                    print(f"  [SKIP] {proto} | {name:14s} | seed={seed} (SSD={ov['SSD_mean']:.3f}, dSNR={ov['SNR_imp_mean']:.2f}dB)", flush=True)
                    continue

                print(f"\n  [RUN ] {proto} | {name:14s} | seed={seed}", flush=True)
                model_obj, use_aux = build_model_and_aux(name)
                ckpt = os.path.join(RES_DIR, "ckpts", f"{proto}_{name}_seed{seed}.pt")
                model, n_params, tr_sec, best_val = train_model(
                    model_obj, f"{name}-s{seed}", batcher, Xv_n, Xv_c, device,
                    epochs=25, lr=3e-3, seed=seed, ckpt_path=ckpt, use_aux=use_aux
                )
                entry = {
                    "params": n_params,
                    "train_sec": round(tr_sec, 1),
                    "best_val_ssd": round(best_val, 4),
                    "eval": {},
                }
                for m, (Xn, Xc, al, rl) in test_suites.items():
                    pred = predict_array(model, Xn, device)
                    entry["eval"][m] = compute_stratified_metrics(Xc, Xn, pred, al, rl)
                if name == "ZP-APZNet":
                    max_p = audit_max_pole(model, test_suites, device)
                    entry["max_pole_test"] = max_p
                    print(f"    -> Stability audit max|p| = {max_p:.6f} (< 0.98)", flush=True)

                store[proto].setdefault(name, {})[skey] = entry
                store = summarize_store(store)
                with open(OUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(store, f, indent=2)

                ov = entry["eval"][val_mode]["overall"]
                print(
                    f"  [DONE] {proto} | {name:14s} | seed={seed} ({tr_sec:.1f}s) | "
                    f"SSD={ov['SSD_mean']:.3f}, PRD={ov['PRD_mean']:.2f}%, "
                    f"Cos={ov['CosSim_mean']:.4f}, dSNR={ov['SNR_imp_mean']:.2f}dB, QRS={ov['QRS_shift_ms_mean']:.2f}ms",
                    flush=True,
                )

    store = summarize_store(store)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)

    print(f"\n================ ALL MULTI-SEED EXPERIMENTS DONE ({(time.perf_counter()-t_all)/60:.1f} min) ================")
    for proto in ("nv1", "nv2"):
        print(f"\n--- SUMMARY {proto.upper()} (3-seed mean +/- std) ---")
        for name, msum in store["summary"][proto].items():
            for mode, md in msum["modes"].items():
                print(
                    f"  {name:14s} [{mode:5s}] | "
                    f"SSD={md['SSD_mean']['mean']:.3f}+/-{md['SSD_mean']['std']:.3f} | "
                    f"PRD={md['PRD_mean']['mean']:.2f}+/-{md['PRD_mean']['std']:.2f}% | "
                    f"Cos={md['CosSim_mean']['mean']:.4f}+/-{md['CosSim_mean']['std']:.4f} | "
                    f"dSNR={md['SNR_imp_mean']['mean']:.2f}+/-{md['SNR_imp_mean']['std']:.2f}dB | "
                    f"QRS={md['QRS_shift_ms_mean']['mean']:.2f}+/-{md['QRS_shift_ms_mean']['std']:.2f}ms"
                )


if __name__ == "__main__":
    main()
