"""
Download and prepare PhysioNet QT Database (qtdb) and MIT-BIH Noise Stress Test Database (nstdb)
following the exact subject-disjoint benchmark split of DeepFilter (Romero et al., BSPC 2021)
and DeScoD-ECG (Li et al., IEEE JBHI 2023).
"""
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import scipy.signal as sg
import wfdb

PROJ = r"D:\Research_ZP_DiffIIR_ECG"
RAW_QT = os.path.join(PROJ, "data", "qtdb")
RAW_NST = os.path.join(PROJ, "data", "nstdb")
PROC_DIR = os.path.join(PROJ, "data", "processed")

# Exact 14 held-out test records from DeepFilter (Romero et al. 2021) & DeScoD-ECG (Li et al. 2023)
TEST_RECORDS = [
    "sel123", "sel233", "sel302", "sel307", "sel820", "sel853",
    "sel16420", "sel16795", "sele0106", "sele0121", "sel32", "sel49",
    "sel14046", "sel15814",
]


def download_file(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r, open(dest, "wb") as f:
                f.write(r.read())
            return True
        except Exception:
            pass
    return False


def download_physionet():
    os.makedirs(RAW_QT, exist_ok=True)
    os.makedirs(RAW_NST, exist_ok=True)

    # 1. Download NSTDB (bw, ma, em)
    print("Downloading MIT-BIH NSTDB (bw, ma, em)...")
    nst_base = "https://physionet.org/files/nstdb/1.0.0"
    nst_tasks = []
    for rec in ("bw", "ma", "em"):
        for ext in (".hea", ".dat"):
            nst_tasks.append((f"{nst_base}/{rec}{ext}", os.path.join(RAW_NST, f"{rec}{ext}")))
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(download_file, u, d) for u, d in nst_tasks]
        ok = sum(f.result() for f in futs)
    print(f"NSTDB files ready: {ok}/{len(nst_tasks)}")

    # 2. Fetch QTDB record list
    qt_base = "https://physionet.org/files/qtdb/1.0.0"
    rec_file = os.path.join(RAW_QT, "RECORDS")
    assert download_file(f"{qt_base}/RECORDS", rec_file), "Failed to download QTDB RECORDS"
    records = [ln.strip() for ln in open(rec_file) if ln.strip()]
    print(f"QTDB total records: {len(records)}")

    # Download .hea, .dat, .atr (and .pu0 fallback if needed) in parallel
    qt_tasks = []
    for rec in records:
        for ext in (".hea", ".dat", ".atr"):
            qt_tasks.append((f"{qt_base}/{rec}{ext}", os.path.join(RAW_QT, f"{rec}{ext}")))

    ok = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(download_file, u, d): d for u, d in qt_tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            if fut.result():
                ok += 1
            if i % 60 == 0 or i == len(qt_tasks):
                print(f"  QTDB progress: {i}/{len(qt_tasks)} (ok={ok})", flush=True)

    # Verify NSTDB and QTDB readability
    bw = wfdb.rdrecord(os.path.join(RAW_NST, "bw"))
    print(f"Verified NSTDB bw: shape={bw.p_signal.shape}, fs={bw.fs}")
    s0 = wfdb.rdrecord(os.path.join(RAW_QT, TEST_RECORDS[0]))
    print(f"Verified QTDB {TEST_RECORDS[0]}: shape={s0.p_signal.shape}, fs={s0.fs}")
    return records


def build_clean_dataset(records):
    """
    Resample all QTDB records from 250 Hz to 360 Hz, extract beat-centered 512-sample ECG
    segments (matching DeepFilter/DeScoD-ECG), and save clean subject-disjoint splits + NSTDB.
    """
    os.makedirs(PROC_DIR, exist_ok=True)
    seg_len = 512
    half = seg_len // 2

    # Separate test records vs train/val records (strictly subject-disjoint!)
    test_set = set(TEST_RECORDS)
    rem_records = sorted([r for r in records if r not in test_set])
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(rem_records))
    n_val = int(round(0.20 * len(rem_records)))
    val_records = set(rem_records[i] for i in perm[:n_val])
    train_records = set(rem_records[i] for i in perm[n_val:])

    print(f"Subject-disjoint splits: train={len(train_records)} recs, val={len(val_records)} recs, test={len(test_set)} recs")

    def extract_beats(rec_list):
        beats = []
        rec_ids = []
        r_locs = []
        for idx, rec in enumerate(sorted(rec_list)):
            rec_path = os.path.join(RAW_QT, rec)
            try:
                rd = wfdb.rdrecord(rec_path)
            except Exception as e:
                print(f"  Skip {rec}: {e}")
                continue
            sig = rd.p_signal[:, 0].astype(np.float64)
            # Handle any NaNs cleanly
            if np.isnan(sig).any():
                sig = np.nan_to_num(sig, nan=0.0)
            # Resample 250 Hz -> 360 Hz (exact ratio 36/25)
            sig360 = sg.resample_poly(sig, 36, 25).astype(np.float32)

            # Read beat annotations (.atr) and map sample indices 250 -> 360 Hz
            centers = []
            atr_path = rec_path + ".atr"
            if os.path.exists(atr_path) and os.path.getsize(atr_path) > 0:
                try:
                    ann = wfdb.rdann(rec_path, "atr")
                    beat_syms = set("NLRBAaJSVrFejE/fQ?")
                    for s, sym in zip(ann.sample, ann.symbol):
                        if sym in beat_syms:
                            centers.append(int(round(s * 360.0 / 250.0)))
                except Exception:
                    centers = []
            # Fallback if a record lacks .atr: uniform non-overlapping windows
            if len(centers) < 10:
                centers = list(range(half, len(sig360) - half, seg_len))

            # Center each 512-sample segment on the beat annotation (standard DeepFilter/DeScoD setup)
            # Remove record-level DC offset and reject flat/corrupted windows
            for c in centers:
                if c - half < 0 or c + half > len(sig360):
                    continue
                seg = sig360[c - half : c + half].copy()
                seg = seg - np.mean(seg)
                amp = float(np.max(seg) - np.min(seg))
                if amp < 0.05 or amp > 15.0:
                    continue
                beats.append(seg)
                rec_ids.append(rec)
                # Find exact local QRS peak within +/-25 samples of center for phase-preservation metric
                local_peak = half - 25 + int(np.argmax(np.abs(seg[half - 25 : half + 25])))
                r_locs.append(local_peak)
        return np.asarray(beats, dtype=np.float32), np.asarray(rec_ids), np.asarray(r_locs, dtype=np.int32)

    X_tr, id_tr, r_tr = extract_beats(train_records)
    X_va, id_va, r_va = extract_beats(val_records)
    X_te, id_te, r_te = extract_beats(test_set)
    print(f"Extracted beats (512 @ 360Hz): train={len(X_tr)}, val={len(X_va)}, test={len(X_te)}")

    # Save NSTDB noise recordings (channel 0, float32) split strictly 50/50 train-val vs test
    noises = {}
    for ntype in ("bw", "ma", "em"):
        nrec = wfdb.rdrecord(os.path.join(RAW_NST, ntype))
        nsig = nrec.p_signal[:, 0].astype(np.float32)
        nsig = np.nan_to_num(nsig, nan=0.0)
        mid = len(nsig) // 2
        noises[f"{ntype}_train"] = nsig[:mid]
        noises[f"{ntype}_test"] = nsig[mid:]
        print(f"NSTDB {ntype}: train_len={mid}, test_len={len(nsig)-mid}, fs={nrec.fs}")

    np.savez_compressed(
        os.path.join(PROC_DIR, "qtdb_nstdb_360hz.npz"),
        X_train=X_tr, id_train=id_tr, r_train=r_tr,
        X_val=X_va, id_val=id_va, r_val=r_va,
        X_test=X_te, id_test=id_te, r_test=r_te,
        **noises,
    )
    print("Saved processed dataset to:", os.path.join(PROC_DIR, "qtdb_nstdb_360hz.npz"))


if __name__ == "__main__":
    recs = download_physionet()
    build_clean_dataset(recs)
