"""Unified data preparation for FaceForensics++ and Celeb-DF v2.

Key design decisions
--------------------
* FF++ splits come from the official train/val/test JSON files (ondyari/FaceForensics)
  located at data/splits/ffpp/{train,val,test}.json.
* Celeb-DF test videos are fixed by List_of_testing_videos.txt; remaining videos are
  split 85/15 train/val by identity.
* 15-20 evenly spaced frames are sampled per video (configurable via --frames-per-video).
* Frames with no detectable face are skipped automatically.
* Crops are saved as JPEG q95 at 224x224.
* Manifest columns: dataset, split, video_id, method, label, label_idx, filepath, frame_idx.
* Processing is multiprocessed and resumable: already-written files are skipped.
* After assembly, real/fake balance is enforced per split; a warning is logged if
  training crops < 15,000.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Set, Tuple

import cv2
import pandas as pd
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.face_alignment import FaceAligner
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("prepare_data")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FFPP_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
TRAIN_CROP_WARNING_THRESHOLD = 15_000
_JPEG_PARAMS = [int(cv2.IMWRITE_JPEG_QUALITY), 95]


# ---------------------------------------------------------------------------
# Resumable frame extractor
# ---------------------------------------------------------------------------

def extract_or_load_crops(
    video_path: Path,
    num_samples: int,
    aligner: FaceAligner,
    dest_dir: Path,
    fname_prefix: str,
    *,
    dry_run: bool = False,
) -> List[Tuple[int, Path]]:
    """Extract or load up to *num_samples* (frame_idx, crop_path) from video.

    Resumability:
      If dest_dir / f"{fname_prefix}_f{fidx:04d}.jpg" already exists on disk,
      we immediately reuse it without reading video or running face alignment.
    Frames without a detectable face are skipped.
    """
    if not video_path.exists():
        return []

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []

    start = int(total * 0.1)
    end = int(total * 0.9)
    if end <= start:
        start, end = 0, max(0, total - 1)
    span = max(1, end - start)
    step = max(1, span // num_samples)
    indices = [min(end, start + i * step) for i in range(num_samples)]

    results: List[Tuple[int, Path]] = []
    dest_dir.mkdir(parents=True, exist_ok=True)

    for idx in indices:
        dest = dest_dir / f"{fname_prefix}_f{idx:04d}.jpg"
        if not dry_run and dest.exists() and dest.stat().st_size > 0:
            results.append((idx, dest))
            continue

        if dry_run:
            results.append((idx, dest))
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        crop = aligner.detect_and_align(frame)
        if crop is not None:
            cv2.imwrite(str(dest), crop, _JPEG_PARAMS)
            results.append((idx, dest))

    cap.release()
    return results


# ---------------------------------------------------------------------------
# FF++ helpers
# ---------------------------------------------------------------------------

def load_ffpp_splits(splits_dir: Path) -> Dict[str, List[Tuple[str, str]]]:
    """Load official FF++ pair lists from train/val/test JSON files."""
    result: Dict[str, List[Tuple[str, str]]] = {}
    for split in ("train", "val", "test"):
        path = splits_dir / f"{split}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Official FF++ split file not found: {path}\n"
                "Run: Invoke-WebRequest -Uri https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{split}.json -OutFile {path}"
            )
        with open(path, "r", encoding="utf-8") as f:
            pairs_raw = json.load(f)   # list of [a, b]
        result[split] = [(str(a), str(b)) for a, b in pairs_raw]
        logger.info(f"FF++ {split}: {len(result[split])} pairs loaded.")
    return result


def _process_ffpp_pair_worker(args: tuple) -> List[dict]:
    """Worker function for multiprocessing FF++ pair extraction."""
    (p1, p2, split, raw_dir_str, out_dir_str, methods,
     num_samples, dry_run, margin, target_size) = args

    raw_dir = Path(raw_dir_str)
    out_dir = Path(out_dir_str)
    pair_id = f"{p1}_{p2}"
    aligner = FaceAligner(crop_margin=margin, target_size=target_size)
    records: List[dict] = []

    # 1. Real videos: original/p1.mp4 and original/p2.mp4
    real_dir = out_dir / split / "real"
    for pid in (p1, p2):
        rpath = raw_dir / "original" / f"{pid}.mp4"
        prefix = f"ffpp_{split}_real_{pid}"
        crops = extract_or_load_crops(rpath, num_samples, aligner, real_dir, prefix, dry_run=dry_run)
        for fidx, dest in crops:
            records.append({
                "dataset": "ffpp",
                "split": split,
                "video_id": pid,
                "method": "original",
                "label": "real",
                "label_idx": 0,
                "filepath": str(dest).replace("\\", "/"),
                "frame_idx": fidx,
                "pair_id": pair_id,
            })

    # 2. Fake videos: all 4 methods, both orderings
    fake_dir = out_dir / split / "fake"
    for method in methods:
        for a, b in ((p1, p2), (p2, p1)):
            fpath = raw_dir / method / f"{a}_{b}.mp4"
            vid_id = f"{a}_{b}"
            prefix = f"ffpp_{split}_fake_{method}_{vid_id}"
            crops = extract_or_load_crops(fpath, num_samples, aligner, fake_dir, prefix, dry_run=dry_run)
            for fidx, dest in crops:
                records.append({
                    "dataset": "ffpp",
                    "split": split,
                    "video_id": vid_id,
                    "method": method,
                    "label": "fake",
                    "label_idx": 1,
                    "filepath": str(dest).replace("\\", "/"),
                    "frame_idx": fidx,
                    "pair_id": pair_id,
                })

    return records


def process_ffpp(
    raw_dir: Path,
    out_dir: Path,
    ffpp_splits: Dict[str, List[Tuple[str, str]]],
    num_samples: int,
    methods: List[str],
    dry_run: bool,
    num_workers: int,
    margin: float,
    target_size: int,
) -> List[dict]:
    """Extract all FF++ crops using multiprocessing."""
    all_records: List[dict] = []

    for split, pairs in ffpp_splits.items():
        logger.info(f"FF++ {split}: processing {len(pairs)} pairs "
                    f"({len(pairs) * len(methods) * 2} fake videos)...")

        worker_args = [
            (p1, p2, split, str(raw_dir), str(out_dir), methods,
             num_samples, dry_run, margin, target_size)
            for p1, p2 in pairs
        ]

        split_records: List[dict] = []
        if num_workers > 1 and not dry_run:
            with mp.Pool(num_workers) as pool:
                for recs in tqdm(
                    pool.imap_unordered(_process_ffpp_pair_worker, worker_args),
                    total=len(worker_args),
                    desc=f"FF++ {split}",
                ):
                    split_records.extend(recs)
        else:
            for wa in tqdm(worker_args, desc=f"FF++ {split}"):
                split_records.extend(_process_ffpp_pair_worker(wa))

        all_records.extend(split_records)
        logger.info(f"FF++ {split}: {len(split_records)} crop records collected.")

    return all_records


# ---------------------------------------------------------------------------
# Celeb-DF helpers
# ---------------------------------------------------------------------------

def load_celebdf_test_set(raw_dir: Path) -> Set[str]:
    """Return relative paths from List_of_testing_videos.txt (e.g. 'Celeb-real/id0.mp4')."""
    test_file = raw_dir / "List_of_testing_videos.txt"
    if not test_file.exists():
        logger.warning(f"Celeb-DF test list not found: {test_file}")
        return set()
    test_vids: Set[str] = set()
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                test_vids.add(parts[1].replace("\\", "/"))
    logger.info(f"Celeb-DF: {len(test_vids)} official test videos loaded.")
    return test_vids


def _process_celebdf_video_worker(args: tuple) -> List[dict]:
    """Worker function for multiprocessing Celeb-DF video extraction."""
    (video_path_str, label, video_id, method, split, out_dir_str,
     num_samples, dry_run, margin, target_size) = args

    video_path = Path(video_path_str)
    out_dir = Path(out_dir_str)
    aligner = FaceAligner(crop_margin=margin, target_size=target_size)
    label_idx = 0 if label == "real" else 1
    clean_id = video_id.replace("/", "_")
    target_dir = out_dir / split / label
    prefix = f"celebdf_{split}_{label}_{clean_id}"

    crops = extract_or_load_crops(video_path, num_samples, aligner, target_dir, prefix, dry_run=dry_run)
    records: List[dict] = []
    for fidx, dest in crops:
        records.append({
            "dataset": "celebdf",
            "split": split,
            "video_id": video_id,
            "method": method,
            "label": label,
            "label_idx": label_idx,
            "filepath": str(dest).replace("\\", "/"),
            "frame_idx": fidx,
            "pair_id": clean_id,
        })

    return records


def process_celebdf(
    raw_dir: Path,
    out_dir: Path,
    test_vids: Set[str],
    num_samples: int,
    dry_run: bool,
    num_workers: int,
    margin: float,
    target_size: int,
    rng: random.Random,
) -> List[dict]:
    """Split Celeb-DF by official test list; split remaining 85/15 by identity."""
    celeb_real = sorted((raw_dir / "Celeb-real").glob("*.mp4"))
    yt_real = sorted((raw_dir / "YouTube-real").glob("*.mp4"))
    synth = sorted((raw_dir / "Celeb-synthesis").glob("*.mp4"))

    # --- Build test items (official list) ---
    def _item(f: Path, folder: str, label: str, method: str):
        return (f, label, f"{folder}/{f.stem}", method)

    test_items = []
    train_val_real: List = []
    train_val_synth: List = []

    for f in celeb_real:
        rel = f"Celeb-real/{f.name}"
        (test_items if rel in test_vids else train_val_real).append(
            _item(f, "Celeb-real", "real", "original")
        )
    for f in yt_real:
        rel = f"YouTube-real/{f.name}"
        (test_items if rel in test_vids else train_val_real).append(
            _item(f, "YouTube-real", "real", "original")
        )
    for f in synth:
        rel = f"Celeb-synthesis/{f.name}"
        (test_items if rel in test_vids else train_val_synth).append(
            _item(f, "Celeb-synthesis", "fake", "synthesis")
        )

    logger.info(
        f"Celeb-DF test: {len(test_items)} videos | "
        f"train/val pool: {len(train_val_real)} real + {len(train_val_synth)} synth"
    )

    # --- Split remaining real by celebrity ID (85/15) ---
    celeb_ids = sorted({f.stem.split("_")[0] for f, _, _, _ in train_val_real
                        if "Celeb-real" in str(f)})
    rng.shuffle(celeb_ids)
    n_train_ids = max(1, int(round(0.85 * len(celeb_ids))))
    train_ids = set(celeb_ids[:n_train_ids])
    val_ids = set(celeb_ids[n_train_ids:])

    train_real: List = []
    val_real: List = []
    for item in train_val_real:
        f = item[0]
        cid = f.stem.split("_")[0]
        if "Celeb-real" in str(f):
            (train_real if cid in train_ids else val_real).append(item)
        else:
            # YouTube-real: 85/15 by position
            (train_real if len(train_real) < int(0.85 * len(train_val_real)) else val_real).append(item)

    # Synthesis: match identity splits where possible, else 85/15 positional
    train_synth: List = []
    val_synth: List = []
    for item in train_val_synth:
        f = item[0]
        parts = f.stem.split("_")
        src_id = parts[0] if parts else ""
        dst_id = parts[1] if len(parts) > 1 else ""
        if src_id in train_ids and dst_id in train_ids:
            train_synth.append(item)
        elif src_id in val_ids and dst_id in val_ids:
            val_synth.append(item)
        else:
            # cross-identity: assign proportionally
            (train_synth if rng.random() < 0.85 else val_synth).append(item)

    split_map: Dict[str, List] = {
        "train": train_real + train_synth,
        "val": val_real + val_synth,
        "test": test_items,
    }

    for split, items in split_map.items():
        n_r = sum(1 for it in items if it[1] == "real")
        n_f = sum(1 for it in items if it[1] == "fake")
        logger.info(f"Celeb-DF {split}: {len(items)} videos ({n_r} real, {n_f} fake)")

    all_records: List[dict] = []
    for split, items in split_map.items():
        worker_args = [
            (str(f), label, vid_id, method, split, str(out_dir),
             num_samples, dry_run, margin, target_size)
            for f, label, vid_id, method in items
        ]
        split_records: List[dict] = []
        if num_workers > 1 and not dry_run:
            with mp.Pool(num_workers) as pool:
                for recs in tqdm(
                    pool.imap_unordered(_process_celebdf_video_worker, worker_args),
                    total=len(worker_args),
                    desc=f"Celeb-DF {split}",
                ):
                    split_records.extend(recs)
        else:
            for wa in tqdm(worker_args, desc=f"Celeb-DF {split}"):
                split_records.extend(_process_celebdf_video_worker(wa))

        all_records.extend(split_records)
        logger.info(f"Celeb-DF {split}: {len(split_records)} crop records collected.")

    return all_records


# ---------------------------------------------------------------------------
# Balancing
# ---------------------------------------------------------------------------

def balance_split(records: List[dict], split: str, rng: random.Random) -> List[dict]:
    """Downsample the majority class to enforce exact 1:1 real/fake balance.

    For fake frames, downsampling is spread uniformly across methods so that
    each manipulation type is represented proportionally.
    Existing files on disk are retained as an extraction cache for fast resumption.
    """
    real = [r for r in records if r["label"] == "real"]
    fake = [r for r in records if r["label"] == "fake"]
    target = min(len(real), len(fake))

    if target == 0:
        logger.warning(f"Split {split}: zero real or fake samples – returning unbalanced.")
        return records

    rng.shuffle(real)
    # Downsample fake proportionally across methods
    if len(fake) > target:
        methods = list(sorted({r.get("method", "unknown") for r in fake}))
        per_method = target // max(1, len(methods))
        balanced_fake: List[dict] = []
        remainder = target
        for m in methods:
            m_items = [r for r in fake if r.get("method") == m]
            rng.shuffle(m_items)
            take = min(len(m_items), per_method)
            balanced_fake.extend(m_items[:take])
            remainder -= take
        # fill remainder from whatever is left
        leftover = [r for r in fake if r not in balanced_fake]
        rng.shuffle(leftover)
        balanced_fake.extend(leftover[:remainder])
        fake = balanced_fake[:target]
    else:
        rng.shuffle(fake)
        fake = fake[:target]

    real = real[:target]

    logger.info(f"Balance {split}: real={len(real)}, fake={len(fake)} (1:1 balanced)")
    return real + fake


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame) -> None:
    """Print a formatted dataset summary table."""
    print("\n" + "=" * 80)
    print("   DATASET PREPARATION SUMMARY")
    print("=" * 80)
    print(f"{'Dataset':<10} | {'Split':<8} | {'Method':<18} | {'Real':<8} | {'Fake':<8} | {'Total'}")
    print("-" * 80)

    for dname in sorted(df["dataset"].unique()):
        for sname in ["train", "val", "test"]:
            sub = df[(df["dataset"] == dname) & (df["split"] == sname)]
            if sub.empty:
                continue
            for method in sorted(sub["method"].unique()):
                msub = sub[sub["method"] == method]
                r = int((msub["label"] == "real").sum())
                f = int((msub["label"] == "fake").sum())
                print(f"{dname:<10} | {sname:<8} | {method:<18} | {r:<8} | {f:<8} | {len(msub)}")

    print("-" * 80)
    for sname in ["train", "val", "test"]:
        sub = df[df["split"] == sname]
        r = int((sub["label"] == "real").sum())
        f = int((sub["label"] == "fake").sum())
        print(f"{'TOTAL':<10} | {sname:<8} | {'all':<18} | {r:<8} | {f:<8} | {len(sub)}")
    print("=" * 80 + "\n")

    train_total = len(df[df["split"] == "train"])
    if train_total < TRAIN_CROP_WARNING_THRESHOLD:
        print(
            f"⚠️  WARNING: Total training crops ({train_total}) is below the "
            f"recommended {TRAIN_CROP_WARNING_THRESHOLD:,}. "
            "Consider increasing --frames-per-video or using more videos."
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare FF++ and Celeb-DF v2 datasets with aligned 224x224 JPEG crops."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--dataset", default="all", choices=["all", "ffpp", "celebdf"])
    parser.add_argument(
        "--frames-per-video", type=int, default=None,
        help="Frames to sample per video (default from config, else 15)."
    )
    parser.add_argument("--workers", type=int, default=None,
                        help="Multiprocessing workers (default: half of CPU count).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute splits without writing any images.")
    parser.add_argument("--ffpp-splits-dir", default="data/splits/ffpp",
                        help="Directory containing official train/val/test JSON files.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", 42)
    set_seed(seed)
    rng = random.Random(seed)

    ds_cfg = cfg.get("dataset", {})
    margin = ds_cfg.get("crop_margin", 0.25)
    target_size = ds_cfg.get("image_size", 224)
    out_dir = Path(ds_cfg.get("processed_dir", "data/faces"))
    manifest_path = Path(ds_cfg.get("manifest_path", "data/faces/manifest.csv"))

    frames_per_video = (
        args.frames_per_video
        or ds_cfg.get("ffpp", {}).get("frames_per_video")
        or ds_cfg.get("celebdf", {}).get("frames_per_video")
        or 15
    )

    num_workers = args.workers or max(1, mp.cpu_count() // 2)
    logger.info(
        f"frames_per_video={frames_per_video}, workers={num_workers}, "
        f"dry_run={args.dry_run}"
    )

    all_records: List[dict] = []

    # ==== FaceForensics++ ====
    if args.dataset in ("all", "ffpp"):
        ffpp_cfg = ds_cfg.get("ffpp", {})
        ffpp_raw = Path(ffpp_cfg.get("raw_dir", ds_cfg.get("raw_dataset_dir", "")))
        splits_dir = Path(args.ffpp_splits_dir)

        if ffpp_raw.exists():
            logger.info(f"Processing FF++ from: {ffpp_raw}")
            methods = ffpp_cfg.get("fake_folders", FFPP_METHODS)
            ffpp_splits = load_ffpp_splits(splits_dir)

            ffpp_records = process_ffpp(
                raw_dir=ffpp_raw,
                out_dir=out_dir,
                ffpp_splits=ffpp_splits,
                num_samples=frames_per_video,
                methods=methods,
                dry_run=args.dry_run,
                num_workers=num_workers,
                margin=margin,
                target_size=target_size,
            )

            # Balance per split
            for split in ("train", "val", "test"):
                split_recs = [r for r in ffpp_records if r["split"] == split]
                balanced = balance_split(split_recs, f"ffpp_{split}", rng)
                all_records.extend(balanced)

            # Checkpoint partial manifest after FF++
            if not args.dry_run and all_records:
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(all_records).to_csv(manifest_path, index=False)
                logger.info(f"Intermediate manifest saved: {manifest_path} ({len(all_records)} crops)")
        else:
            logger.warning(f"FF++ not found at {ffpp_raw}. Skipping.")

    # ==== Celeb-DF v2 ====
    if args.dataset in ("all", "celebdf"):
        celeb_cfg = ds_cfg.get("celebdf", {})
        celeb_raw = Path(celeb_cfg.get("raw_dir", ""))

        if celeb_raw.exists():
            logger.info(f"Processing Celeb-DF from: {celeb_raw}")
            test_vids = load_celebdf_test_set(celeb_raw)

            celebdf_records = process_celebdf(
                raw_dir=celeb_raw,
                out_dir=out_dir,
                test_vids=test_vids,
                num_samples=frames_per_video,
                dry_run=args.dry_run,
                num_workers=num_workers,
                margin=margin,
                target_size=target_size,
                rng=rng,
            )

            for split in ("train", "val", "test"):
                split_recs = [r for r in celebdf_records if r["split"] == split]
                balanced = balance_split(split_recs, f"celebdf_{split}", rng)
                all_records.extend(balanced)
        else:
            logger.warning(f"Celeb-DF not found at {celeb_raw}. Skipping.")

    # ==== Write manifest ====
    if not all_records:
        logger.error("No records collected. Check dataset paths in config.")
        return

    manifest_df = pd.DataFrame(all_records)

    if not args.dry_run:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_df.to_csv(manifest_path, index=False)
        logger.info(f"Manifest written: {manifest_path} ({len(manifest_df)} rows)")

        summary_path = out_dir / "dataset_summary.json"
        summary: dict = {}
        for dname in manifest_df["dataset"].unique():
            summary[dname] = {}
            for sname in ["train", "val", "test"]:
                sub = manifest_df[(manifest_df["dataset"] == dname) & (manifest_df["split"] == sname)]
                summary[dname][sname] = {
                    "real": int((sub["label"] == "real").sum()),
                    "fake": int((sub["label"] == "fake").sum()),
                    "total": len(sub),
                }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print_summary(manifest_df)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Backward-compatibility shim (used by unit tests)
# ---------------------------------------------------------------------------

def split_ffpp_by_identity(
    pairs: List[Tuple[str, str]],
    split_ratios: Dict[str, float],
    rng: random.Random,
) -> Dict[str, List[Tuple[str, str]]]:
    """Split FF++ person pairs into train/val/test with zero identity leakage.

    This is a graph-component-based split kept for unit-test compatibility.
    Production code uses the official ondyari JSON split files via load_ffpp_splits().
    """
    import networkx as nx  # type: ignore

    G = nx.Graph()
    for p1, p2 in pairs:
        G.add_edge(p1, p2)

    components = list(nx.connected_components(G))
    rng.shuffle(components)

    total = len(pairs)
    target_train = int(round(split_ratios.get("train", 0.70) * total))
    target_val = int(round(split_ratios.get("val", 0.15) * total))

    train_pairs: List[Tuple[str, str]] = []
    val_pairs: List[Tuple[str, str]] = []
    test_pairs: List[Tuple[str, str]] = []

    train_ids: set = set()
    val_ids: set = set()
    test_ids: set = set()

    for comp in components:
        comp_pairs = [p for p in pairs if p[0] in comp and p[1] in comp]
        if len(train_pairs) + len(comp_pairs) <= max(1, target_train) or not train_pairs:
            train_pairs.extend(comp_pairs)
            train_ids.update(comp)
        elif len(val_pairs) + len(comp_pairs) <= max(1, target_val) or not val_pairs:
            val_pairs.extend(comp_pairs)
            val_ids.update(comp)
        else:
            test_pairs.extend(comp_pairs)
            test_ids.update(comp)

    if not test_pairs and len(val_pairs) > 1:
        last_comp = [c for c in components if any(p[0] in c for p in val_pairs)][-1]
        moved = [p for p in val_pairs if p[0] in last_comp]
        val_pairs = [p for p in val_pairs if p not in moved]
        val_ids.difference_update(last_comp)
        test_pairs.extend(moved)
        test_ids.update(last_comp)

    assert train_ids.isdisjoint(val_ids), f"Train/Val identity leakage: {train_ids & val_ids}"
    assert train_ids.isdisjoint(test_ids), f"Train/Test identity leakage: {train_ids & test_ids}"
    assert val_ids.isdisjoint(test_ids), f"Val/Test identity leakage: {val_ids & test_ids}"

    return {"train": train_pairs, "val": val_pairs, "test": test_pairs}
