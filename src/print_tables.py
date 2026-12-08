"""
Programmatically print summary tables and exact LaTeX table rows directly from
results_nv1.json and results_nv2.json (zero manual transcription errors).
"""
import json
import os

RES_DIR = r"D:\Research_ZP_DiffIIR_ECG\results"


def fmt_pm(mean, std, d=3):
    return f"{mean:.{d}f} ± {std:.{d}f}"


def summarize(proto):
    fp = os.path.join(RES_DIR, f"results_{proto}.json")
    if not os.path.exists(fp):
        print(f"Missing {fp}")
        return
    r = json.load(open(fp, encoding="utf-8"))
    print(f"\n================ {proto.upper()} (test={r['n_test']} beats) ================")
    modes = list(next(iter(r["models"].values()))["eval"].keys())
    for m in modes:
        print(f"\n--- Noise mode: {m.upper()} ---")
        print(f"{'Model':20s} | {'Params':>8s} | {'GPU20s':>7s} | {'SSD':>7s} | {'MAD':>6s} | {'PRD%':>6s} | {'CosSim':>7s} | {'dSNR':>6s} | {'QRSms':>6s}")
        print("-" * 96)
        for name, entry in r["models"].items():
            ov = entry["eval"][m]["overall"]
            par = f"{entry['params']:,d}" if entry["params"] > 0 else "0"
            gpu = f"{entry.get('latency', {}).get('gpu_20s_ms', 0.0):.2f}ms" if entry["params"] > 0 else "-"
            print(
                f"{name:20s} | {par:>8s} | {gpu:>7s} | "
                f"{ov['SSD_mean']:7.3f} | {ov['MAD_mean']:6.3f} | {ov['PRD_mean']:6.2f} | "
                f"{ov['CosSim_mean']:7.4f} | {ov['SNR_imp_mean']:6.2f} | {ov['QRS_shift_ms_mean']:6.2f}"
            )
    if proto == "nv1":
        print("\n--- NV1 Stratified SSD across amplitude bins ---")
        bins = ["0.2-0.6", "0.6-1.0", "1.0-1.5", "1.5-2.0"]
        print(f"{'Model':20s} | " + " | ".join(f"{b:>9s}" for b in bins))
        print("-" * 72)
        for name, entry in r["models"].items():
            ev = entry["eval"]["bw"]
            vals = " | ".join(f"{ev[b]['SSD_mean']:9.3f}" for b in bins)
            print(f"{name:20s} | {vals}")


if __name__ == "__main__":
    summarize("nv1")
    summarize("nv2")
