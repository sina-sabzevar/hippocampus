"""Collect all result files into one table: mean over seeds (and spread) per experiment.

Usage: python -m hippo.summary --out runs       (writes runs/summary.csv and prints it)"""
import argparse, csv, glob, os, re
from collections import defaultdict
import numpy as np

COLS = [("HarP", lambda r: r["ds"] == "HarP"), ("HarP_CN", lambda r: r["g"] == "CN"), ("HarP_MCI", lambda r: r["g"] == "MCI"),
        ("HarP_AD", lambda r: r["g"] == "AD"), ("Dryad", lambda r: r["ds"] == "Dryad"), ("CC359", lambda r: r["ds"] == "CC359"),
        ("MSD", lambda r: r["ds"] == "MSD")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(a.out, "res_*.csv"))):
        name = os.path.basename(p)[4:-4]; runs[re.sub(r"_s\d+$", "", name)].append(list(csv.DictReader(open(p))))
    head = ["experiment", "seeds"] + [f"{c}_{m}" for c, _ in COLS for m in ("dice", "dice_sd", "hd95", "vol_ratio")]
    rows = []
    for name, seeds in runs.items():
        row = [name, len(seeds)]
        for _, sel in COLS:
            per = []
            for R in seeds:
                v = [(float(r["dice"]), float(r["hd95"]), float(r["pv"]) / max(float(r["tv"]), 1)) for r in R if sel(r)]
                if v: per.append(np.nanmean(np.array(v), 0))
            if per:
                per = np.array(per); m = per.mean(0)
                row += ["%.3f" % m[0], "%.3f" % per[:, 0].std(), "%.2f" % m[1], "%.2f" % m[2]]
            else:
                row += ["", "", "", ""]
        rows.append(row)
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    print("experiment".ljust(22), " ".join(c.rjust(16) for c, _ in COLS), "   (Dice / volume ratio)")
    for r in rows:
        print(r[0].ljust(22), " ".join((f"{r[2 + 4 * k]} / {r[5 + 4 * k]}" if r[2 + 4 * k] else "-").rjust(16) for k in range(len(COLS))))


if __name__ == "__main__":
    main()
