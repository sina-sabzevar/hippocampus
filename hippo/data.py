"""Build one cached array file from the four preprocessed dataset folders.

Usage:
  python -m hippo.data --root /content/data --adni /content/data/harp_cases_with_adni.csv --out /content/data.npz

--root must contain HarP/, Dryad/, CC359/ and MSD/, each with <split>/<case>/{image,label}.nii.gz.
The ADNI table gives the diagnosis of each HarP case: either the ADNI search download
(columns Subject, Group) or a table with columns case, group."""
import argparse, csv, glob, os
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--adni", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    diag = {}
    if a.adni:
        for r in csv.DictReader(open(a.adni)):
            if "case" in r: diag[r["case"]] = r["group"]          # joined table: one row per case
            else: diag[r["Subject"]] = r["Group"]                 # ADNI download: one row per image
    X, Y, M = [], [], []
    for ds in ("HarP", "Dryad", "CC359", "MSD"):
        cases = sorted(glob.glob(os.path.join(a.root, ds, "*", "*", "image.nii.gz")))
        if not cases:  # tolerate one extra folder level, e.g. MSD/hippocampus/train/...
            cases = sorted(glob.glob(os.path.join(a.root, ds, "*", "*", "*", "image.nii.gz")))
        for p in cases:
            d = os.path.dirname(p)
            sp, cid = d.split(os.sep)[-2], d.split(os.sep)[-1]
            # crop 64^3 to 48x64x48: the image box never reaches the removed margins
            img = np.asanyarray(nib.load(p).dataobj)[8:56, :, 8:56]
            lab = np.asanyarray(nib.load(os.path.join(d, "label.nii.gz")).dataobj)[8:56, :, 8:56] > 0
            g = ""
            if ds == "Dryad":
                lab = ndi.binary_fill_holes(lab)  # Dryad labels have enclosed pinholes
                g = "young"
            if ds == "HarP":
                g = diag.get(cid, diag.get(cid[:-2], ""))
            if ds == "CC359":
                q = cid.split("_")
                g = q[1] + "_" + q[2]
            subj = cid if ds == "MSD" else cid[:-2]
            X.append(img.astype(np.float16)); Y.append(lab.astype(np.uint8)); M.append((ds, sp, cid, subj, g))
        print(ds, len(cases), "cases")
    np.savez(a.out, X=np.array(X), Y=np.array(Y), M=np.array(M))
    print("saved", a.out, np.array(X).shape)


if __name__ == "__main__":
    main()
