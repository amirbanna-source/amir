"""Reproduce the historical conventional-only summary from pinned public logs.

This script reads saved JSON notebook output without executing notebook code
or reading any image content. Python 3.9+ standard library only.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REVISION = "2b53930e7403c5bfcab3abe2db3ab1ccabb92761"
REPOSITORY = "https://raw.githubusercontent.com/amirbanna-source/amir/"
SPLIT = "0339f080771817630bd0420c8dbef55b650000ecb9001718d1ec84e296487af2"
SEEDS = {42, 43, 44}
METRICS = (
    "validation_accuracy", "test_macro_f1", "test_balanced_accuracy",
    "test_malignant_sensitivity", "test_specificity", "test_roc_auc",
)
# condition, descriptive label, notebook path in notebooks/, expected SHA-256
SOURCES = (
    ("real_only", "No augmentation", "02_isis2019_Cnn_creation_and_execution_on_unaugmented_dataset.ipynb", "ab4e4e5594ee9b01ae5420e94342288af567637980280a62d6c62dc622c9c502"),
    ("combined", "Conventional combined", "03.0_isic2019_conventional_augmentation.ipynb", "cd86a920d0d5e0af6befea30823a5af087ceecb907f3cb2c92a900e140508b3c"),
    ("brightness", "Random brightness", "03.1_isic2019_brightness_only.ipynb", "179b8fc03a881077254d818608abc18286b6a7ea4997a7174602604d6694a3dd"),
    ("contrast", "Random contrast", "03.2_isic2019_contrast_only.ipynb", "595ba0f51fd066dca051c5e2ae8724926a38ad83915ce50e270f2bb3de5e6c23"),
    ("crop", "Random crop", "03.3_isic2019_crop_only.ipynb", "14657147e5c1a067ad99d45d30a29019f00ce067aa9f0ba31b4a0a608bf877a9"),
    ("rotation", "Random rotation", "03.4_isic2019_rotation_only.ipynb", "38bbdd2dd81d8b5a89b9fdcdaa6def5be3d6e08a46d6673a69f27b5db1637ddf"),
    ("translation", "Random translation", "03.5_isic2019_translation_only.ipynb", "643c9e5ebf668003edfbdda215c489486a29f2adb293c146aa5bb1e2256fef7f"),
    ("zoom", "Random zoom", "03.6_isic2019_zoom_only.ipynb", "0b24a43e0fe61580bebeb921e67b487a6996542b039fee98e8386458c59a761c"),
)


def load_source(source, notebook_dir):
    condition, label, name, digest = source
    if notebook_dir is None:
        with urlopen(f"{REPOSITORY}{REVISION}/notebooks/{name}", timeout=25) as response:
            data = response.read()
    else:
        data = (notebook_dir / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name}: file differs from the verified notebook revision")
    d = json.loads(data)
    lines = []
    for cell in d["cells"]:
        for output in cell.get("outputs", []):
            value = output.get("text", "")
            lines += (value if isinstance(value, str) else "".join(value)).splitlines()
    marker = "BINARY_RUN_COMPLETE "
    records = [json.loads(line.split(marker, 1)[1]) for line in lines if marker in line]
    if {r["split_fingerprint"] for r in records} != {SPLIT}:
        raise ValueError(f"{name}: unexpected historical split")
    return condition, label, records


def aggregate(condition, label, records):
    levels = {}
    if condition in {"real_only", "combined"}:
        levels[""] = records
    else:
        column = condition + "_factor"
        for row in records:
            levels.setdefault(row[column], []).append(row)
        if len(levels) != 6:
            raise ValueError(f"{condition}: expected 6 settings")
    for subset in levels.values():
        if len(subset) != 3 or {r["seed"] for r in subset} != SEEDS:
            raise ValueError(f"{condition}: expected one completed log per seed")
    # Use validation accuracy only; ties resolve to the smaller numeric setting.
    setting = max(sorted(levels), key=lambda k: statistics.mean(r["validation_accuracy"] for r in levels[k]))
    row = {"condition": condition, "label": label, "setting": setting}
    for metric in METRICS:
        values = [r[metric] for r in levels[setting]]
        row[f"{metric}_mean"] = statistics.mean(values)
        row[f"{metric}_se"] = statistics.stdev(values) / math.sqrt(len(values))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook-dir", type=Path, help="directory with the pinned public notebooks; default downloads them")
    parser.add_argument("--output", type=Path, required=True, help="path for the aggregate CSV")
    opts = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [aggregate(*item) for item in pool.map(lambda s: load_source(s, opts.notebook_dir), SOURCES)]
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    with opts.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
