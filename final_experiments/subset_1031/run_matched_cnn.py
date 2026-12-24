"""Refit the three matched CNN conditions with the adjusted architecture."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image

import matched_classifier as classifier
from study_split import MANIFEST_NAME, SPLIT_SHA, read_split


def resolve_real_images(directory, frame):
    image_ids = set(frame.image_id)
    matches = {}
    hashes = {}
    for path in sorted(directory.rglob("*")):
        image_id = path.stem.upper()
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or image_id not in image_ids or not path.is_file():
            continue
        digest = classifier.sha256_file(path)
        if image_id in matches:
            if hashes[image_id] != digest:
                raise ValueError(f"Conflicting source files for {image_id}")
            continue
        with Image.open(path) as image:
            if image.mode != "RGB":
                raise ValueError(f"Expected RGB image: {path.name}")
            image.load()
        matches[image_id] = str(path)
        hashes[image_id] = digest
    if missing := image_ids - matches.keys():
        raise FileNotFoundError(f"Missing {len(missing)} real training or validation images.")
    fingerprint = hashlib.sha256("".join(
        f"{image_id},{digest}\n" for image_id, digest in sorted(hashes.items())
    ).encode()).hexdigest()
    resolved = frame.assign(path=frame.image_id.map(matches), source="real")
    return resolved, fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Original Skin Cancer ISIC image folder")
    parser.add_argument("--pool", type=Path, required=True, help="Existing synthetic_pool folder containing its CSV and JSON records")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for the new CNN runs")
    args = parser.parse_args()
    manifest = Path(__file__).with_name(MANIFEST_NAME)
    cohort = read_split(manifest)
    real, fingerprint = resolve_real_images(args.images, cohort.loc[cohort.split.isin(["train", "val"])])
    train = real.loc[real.split == "train"].sort_values("image_id").reset_index(drop=True)
    validation = real.loc[real.split == "val"].sort_values("image_id").reset_index(drop=True)
    pool, pool_info = classifier.prepare_pool(
        cohort, args.pool / "pool_manifest.csv", args.pool / "pool_provenance.json",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    initial = args.output / "shared_initial_weights"
    baseline = pd.read_csv(args.output / "real_only" / "results.csv")
    if baseline.seed.tolist() != [42, 43, 44]:
        raise ValueError("The matched baseline must contain all three seeds.")
    import hashlib
    import numpy as np
    for row in baseline.itertuples():
        with np.load(initial / f"initial_weights_seed{row.seed}.npz", allow_pickle=False) as arrays:
            digest = hashlib.sha256(b"".join(arrays[f"arr_{i}"].tobytes() for i in range(len(arrays.files)))).hexdigest()
        if digest != row.initial_weights_sha256:
            raise ValueError(f"Initial weights do not match the baseline for seed {row.seed}.")
    provenance = {
        "split_fingerprint": SPLIT_SHA,
        "real_inputs_sha256": fingerprint,
        "test_image_content_read": False,
    }
    tables = []
    for condition, synthetic in (
        ("real_only", None), ("real_gan", pool), ("real_gan_conventional", pool),
    ):
        out = args.output / condition
        settings = provenance if synthetic is None else {**provenance, **pool_info}
        if out.exists():
            previous = json.loads((out / "config.json").read_text())
            identical = all(previous.get(key) == value for key, value in settings.items())
            if previous.get("status") != "complete" or not identical or previous.get("architecture") != "three max-pooling layers and global average pooling":
                raise ValueError(f"Incomplete or incompatible output in {out}. Choose a new output directory.")
            scores = pd.read_csv(out / "results.csv")
        else:
            scores = classifier.run_experiment(train, validation, synthetic, settings, out, condition, initial)
        tables.append(scores)
    results = pd.concat(tables, ignore_index=True)
    if results.groupby("seed").initial_weights_sha256.nunique().ne(1).any():
        raise ValueError("Runs with the same seed do not share identical initial weights.")
    results.to_csv(args.output / "matched_validation_results.csv", index=False)


if __name__ == "__main__":
    main()
