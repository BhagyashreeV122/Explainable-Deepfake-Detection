"""Package a balanced subset of face crops into one zip for Kaggle."""
import argparse
import random
import zipfile
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/faces/manifest.csv")
    ap.add_argument("--out", default="faces_upload.zip")
    ap.add_argument("--max-train-per-class", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    print("Columns found:", list(df.columns))

    path_col = None
    for c in df.columns:
        if df[c].astype(str).str.lower().str.endswith(".jpg").all():
            path_col = c
            break
    if path_col is None:
        raise SystemExit("Could not find the image path column. Send me the columns printed above.")
    print("Using path column:", path_col)

    rng = random.Random(a.seed)
    keep = []
    for split, g in df.groupby("split"):
        if split == "train":
            for _, gg in g.groupby("label"):
                idx = list(gg.index)
                rng.shuffle(idx)
                keep.extend(idx[: a.max_train_per_class])
        else:
            keep.extend(g.index)
    sub = df.loc[sorted(keep)].copy()

    def resolve(p: str):
        for cand in (Path(p), Path("data/faces") / p, Path("data") / p):
            if cand.exists():
                return cand
        return None

    rows, missing = [], 0
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_STORED) as z:
        for i, p in zip(sub.index, sub[path_col]):
            f = resolve(str(p))
            if f is None:
                missing += 1
                continue
            arc = "data/faces/" + "/".join(f.parts[-3:])
            z.write(f, arcname=arc)
            rows.append((i, arc))
        sub = sub.loc[[r[0] for r in rows]].copy()
        sub[path_col] = [r[1] for r in rows]
        z.writestr("data/faces/manifest.csv", sub.to_csv(index=False))

    print(sub.groupby(["dataset", "split", "label"]).size())
    size_gb = Path(a.out).stat().st_size / 1e9
    print(f"DONE: {a.out} ({size_gb:.2f} GB). Missing files: {missing}")


if __name__ == "__main__":
    main()