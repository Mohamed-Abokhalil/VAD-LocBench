"""Unpack the released score and ground-truth archives (GitHub Release assets) into the layout the scripts expect.

python scripts/restore_assets.py --assets <folder with vadlf_scores.zip, vadlf_gt.zip, MANIFEST.csv>

  vadlf_gt.zip      -> data/annotations/<ds>/test_gt.npz
  vadlf_scores.zip  -> results/<run>/<file>.npz   (original paths from MANIFEST.csv, column results_path)
Every score file is checked against its SHA-256 in MANIFEST.csv.
"""
import argparse
import csv
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    a = ap.parse_args()
    A = Path(a.assets)
    with zipfile.ZipFile(A / "vadlf_gt.zip") as z:
        for n in z.namelist():
            if n.endswith("_test_gt.npz"):
                ds = Path(n).name.split("_")[0]
                out = ROOT / f"data/annotations/{ds}/test_gt.npz"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(n))
    rows = list(csv.DictReader(open(A / "MANIFEST.csv", encoding="utf-8")))
    bad = 0
    with zipfile.ZipFile(A / "vadlf_scores.zip") as z:
        for r in rows:
            b = z.read(r["file"])
            if hashlib.sha256(b).hexdigest() != r["sha256"]:
                bad += 1
                print("SHA mismatch:", r["file"])
                continue
            out = ROOT / "results" / r["results_path"]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b)
    print(f"restored {len(rows) - bad} score files and the GT of 3 datasets; SHA mismatches: {bad}")


if __name__ == "__main__":
    main()
