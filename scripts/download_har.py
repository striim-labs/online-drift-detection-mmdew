#!/usr/bin/env python3
"""Download and preprocess the UCI HAR dataset.

Downloads from: https://archive.ics.uci.edu/static/public/240/
Produces: data/har/train.csv and data/har/test.csv

Each CSV has 561 feature columns + "Activity" + "subject" columns,
matching the format expected by the reference implementation's HAR class.
"""

import os
import zipfile
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
OUT_DIR = Path("data/har")


def _load_split(base: Path, split: str) -> "pd.DataFrame":
    import pandas as pd

    x_path = base / split / f"X_{split}.txt"
    y_path = base / split / f"y_{split}.txt"
    subj_path = base / split / f"subject_{split}.txt"
    feat_path = base / "features.txt"
    label_path = base / "activity_labels.txt"

    features = pd.read_csv(
        feat_path, sep=r"\s+", header=None, names=["idx", "name"]
    )
    col_names = features["name"].tolist()
    # Handle duplicate feature names
    seen: dict[str, int] = {}
    unique_names: list[str] = []
    for name in col_names:
        if name in seen:
            seen[name] += 1
            unique_names.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            unique_names.append(name)

    X = pd.read_csv(x_path, sep=r"\s+", header=None, names=unique_names)
    y = pd.read_csv(y_path, sep=r"\s+", header=None, names=["activity_id"])
    subjects = pd.read_csv(subj_path, sep=r"\s+", header=None, names=["subject"])

    labels = pd.read_csv(
        label_path, sep=r"\s+", header=None, names=["id", "Activity"]
    )
    label_map = dict(zip(labels["id"], labels["Activity"]))
    X["Activity"] = y["activity_id"].map(label_map)
    X["subject"] = subjects["subject"]
    return X


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading HAR dataset from UCI...")
    resp = urlopen(URL)
    outer_zip = zipfile.ZipFile(BytesIO(resp.read()))

    # The outer zip contains an inner zip
    inner_name = [n for n in outer_zip.namelist() if n.endswith(".zip")][0]
    inner_zip = zipfile.ZipFile(BytesIO(outer_zip.read(inner_name)))

    tmp_dir = OUT_DIR / "_raw"
    inner_zip.extractall(tmp_dir)

    base = tmp_dir / "UCI HAR Dataset"
    if not base.exists():
        # Try without space
        candidates = list(tmp_dir.iterdir())
        base = candidates[0] if candidates else tmp_dir

    print("Processing train split...")
    train = _load_split(base, "train")
    train.to_csv(OUT_DIR / "train.csv", index=False)
    print(f"  -> {OUT_DIR / 'train.csv'} ({len(train)} rows)")

    print("Processing test split...")
    test = _load_split(base, "test")
    test.to_csv(OUT_DIR / "test.csv", index=False)
    print(f"  -> {OUT_DIR / 'test.csv'} ({len(test)} rows)")

    # Clean up raw extraction
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print("Done.")


if __name__ == "__main__":
    main()
