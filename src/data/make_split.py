"""Step 2: build the patient-level split for the Cardiomegaly task.

Run:
    python -m src.data.make_split                # PA views only (default)
    python -m src.data.make_split --views all    # PA + AP

Writes DATA_ROOT/splits/cardiomegaly_split.csv with the columns in docs/file_formats.md.

What it does
1. Labels every image Cardiomegaly yes/no and keeps the chosen view(s).
2. Splits PATIENTS (not images) 70/10/20 into train/val/test, separately for patients
   with and without a Cardiomegaly image, so each split gets a similar share of positives.
3. In each split keeps all positives and samples negatives at 1:3 (fixed seed).
4. Marks which TRAIN positives carry the tag at p = 50% (exactly half) and p = 100% (all).
   Validation and test images are never tagged here.
5. Picks the fixed explanation set (150 positive + 150 negative test images) and the
   occlusion subset (50 + 50 of those).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.data.nih import load_metadata

SPLIT_FRACTIONS = {"train": 0.70, "val": 0.10, "test": 0.20}


def assign_patients(patients: np.ndarray, rng: np.random.Generator) -> dict[int, str]:
    patients = patients.copy()
    rng.shuffle(patients)
    n = len(patients)
    n_train = int(round(SPLIT_FRACTIONS["train"] * n))
    n_val = int(round(SPLIT_FRACTIONS["val"] * n))
    out = {}
    for i, pid in enumerate(patients):
        out[int(pid)] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return out


def build_split(meta: pd.DataFrame, views: str, neg_ratio: int, seed: int,
                explain_per_class: int, occlusion_per_class: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    if views != "all":
        meta = meta[meta["view"] == views].copy()

    # 1. Patient-level split, stratified by "patient has any Cardiomegaly image".
    pos_patients = np.sort(meta.loc[meta["label"] == 1, "patient_id"].unique())
    other_patients = np.sort(np.setdiff1d(meta["patient_id"].unique(), pos_patients))
    patient_split = {**assign_patients(pos_patients, rng), **assign_patients(other_patients, rng)}
    meta["split"] = meta["patient_id"].map(patient_split)

    # 2. All positives + negatives at neg_ratio:1 per split.
    parts = []
    for split in ["train", "val", "test"]:
        s = meta[meta["split"] == split]
        pos = s[s["label"] == 1]
        neg_pool = s[s["label"] == 0]
        n_neg = min(len(neg_pool), neg_ratio * len(pos))
        neg = neg_pool.sample(n=n_neg, random_state=int(rng.integers(1 << 31)))
        parts += [pos, neg]
    df = pd.concat(parts).sort_values(["split", "patient_id", "image_id"]).reset_index(drop=True)

    # 3. Tag assignment for training positives (exact shares, fixed seed).
    df["tag_p50"] = False
    df["tag_p100"] = False
    train_pos_idx = df.index[(df["split"] == "train") & (df["label"] == 1)].to_numpy()
    df.loc[train_pos_idx, "tag_p100"] = True
    n_half = int(round(0.5 * len(train_pos_idx)))
    df.loc[rng.choice(train_pos_idx, size=n_half, replace=False), "tag_p50"] = True

    # 4. Fixed explanation set and occlusion subset (test split only).
    df["in_explain_set"] = False
    df["in_occlusion_set"] = False
    for label in (1, 0):
        idx = df.index[(df["split"] == "test") & (df["label"] == label)].to_numpy()
        if len(idx) < explain_per_class:
            raise ValueError(f"Only {len(idx)} test images with label {label}; need {explain_per_class}.")
        chosen = rng.choice(idx, size=explain_per_class, replace=False)
        df.loc[chosen, "in_explain_set"] = True
        df.loc[rng.choice(chosen, size=occlusion_per_class, replace=False), "in_occlusion_set"] = True

    cols = ["image_id", "patient_id", "label", "split", "view", "tag_p50", "tag_p100",
            "in_explain_set", "in_occlusion_set"]
    return df[cols]


def summarise(df: pd.DataFrame) -> None:
    print("\nImages per split (positives / negatives / patients):")
    for split in ["train", "val", "test"]:
        s = df[df["split"] == split]
        print(f"  {split:5s}: {int(s['label'].sum()):5d} pos / {int((s['label'] == 0).sum()):5d} neg"
              f" / {s['patient_id'].nunique():5d} patients")
    print(f"  total: {len(df)} images")
    train_pos = df[(df["split"] == "train") & (df["label"] == 1)]
    print(f"\nTagged training positives: p50 = {int(train_pos['tag_p50'].sum())} of {len(train_pos)},"
          f" p100 = {int(train_pos['tag_p100'].sum())} of {len(train_pos)}")
    print(f"Explanation set: {int(df['in_explain_set'].sum())} images;"
          f" occlusion subset: {int(df['in_occlusion_set'].sum())}")


def check(df: pd.DataFrame) -> None:
    by_patient = df.groupby("patient_id")["split"].nunique()
    assert (by_patient == 1).all(), "A patient appears in more than one split!"
    tagged = df["tag_p50"] | df["tag_p100"]
    assert not (tagged & (df["split"] != "train")).any(), "Tag assigned outside the training split!"
    assert not (tagged & (df["label"] == 0)).any(), "Tag assigned to a negative image!"
    assert not (df["in_explain_set"] & (df["split"] != "test")).any(), "Explanation image outside test split!"
    assert not (df["in_occlusion_set"] & ~df["in_explain_set"]).any(), "Occlusion image outside explanation set!"
    print("\nChecks passed: no patient overlap; tags only on training positives; explanation sets inside test.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", default="PA", choices=["PA", "AP", "all"],
                    help="Which X-ray views to keep (group decision; default PA).")
    ap.add_argument("--neg-ratio", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42, help="Fixed for all runs. Never change after the split is shared.")
    ap.add_argument("--explain-per-class", type=int, default=150)
    ap.add_argument("--occlusion-per-class", type=int, default=50)
    args = ap.parse_args()

    from src.common.paths import DATA_ROOT, NIH_ROOT  # imported here so --help works without .env

    meta = load_metadata(NIH_ROOT)
    print(f"Loaded {len(meta)} images, {int(meta['label'].sum())} with Cardiomegaly"
          f" (views: {meta['view'].value_counts().to_dict()})")
    df = build_split(meta, args.views, args.neg_ratio, args.seed,
                     args.explain_per_class, args.occlusion_per_class)
    summarise(df)
    check(df)

    out = DATA_ROOT / "splits" / "cardiomegaly_split.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
