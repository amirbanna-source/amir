"""Reproduce the exploratory thesis-review analyses from four local archives.

The program does not train a model or export image-level predictions. It writes
aggregate JSON and a learning-curve plot to a directory of your choice.
"""
import argparse
import hashlib
import io
import json
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONDITIONS = ("real_only", "real_gan", "real_gan_conventional")
TITLES = ("Real only", "Real + GAN", "Real + GAN + conventional")
SEEDS = (42, 43, 44)
ARCHIVES = tuple(f"Matched_{key}.zip" for key in
                 ("Baseline_Results", "GAN_Subset_Results", "Final_Test_Input", "Final_Test_Results"))


def read_csv(archive, name):
    return pd.read_csv(io.BytesIO(archive.read(name)))


def ordered_scores(archive, name, cohort):
    predictions = read_csv(archive, name).sort_values("image_id")
    for field in ("image_id", "group"):
        if not np.array_equal(predictions[field], cohort[field]):
            raise ValueError(f"{name}: {field} does not match the cohort")
    if "target" in predictions and not np.array_equal(predictions.target, cohort.target):
        raise ValueError(f"{name}: targets do not match the cohort")
    scores = predictions.malignant_probability.to_numpy()
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError(f"{name}: invalid scores")
    if not np.array_equal(scores >= 0.5, predictions.prediction.astype(bool)):
        raise ValueError(f"{name}: predictions do not match the 0.50 threshold")
    return scores


def rates(y, scores, threshold):
    return float((scores[y == 1] >= threshold).mean()), float((scores[y == 0] < threshold).mean())


def weighted_auc(y, scores, weights):
    ordered = np.argsort(scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[ordered])) + 1]
    wt = weights[:, ordered]
    pos = np.add.reduceat(wt * y[ordered], starts, axis=1)
    neg = np.add.reduceat(wt * (1 - y[ordered]), starts, axis=1)
    return (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def contrast(values, i, j):
    delta = values[i] - values[j]
    return {"difference": float(delta[0]), "percentile_95_interval": np.quantile(delta[1:], [0.025, 0.975]).tolist()}


def run(archive_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(10, 8.5), sharex=True, sharey=True, layout="constrained")
    threshold_summary, curves, all_scores = {}, [], []
    with ExitStack() as stack:
        baseline, gan, inputs, final = [stack.enter_context(ZipFile(archive_dir / name)) for name in ARCHIVES]
        manifest = read_csv(inputs, "isic2019_binary_split.csv").sort_values("image_id")
        reference = read_csv(inputs, "validation_reference.csv").set_index(["condition", "seed"], verify_integrity=True)
        if not manifest.image_id.is_unique or manifest.split.value_counts().to_dict() != {"train": 1056, "val": 353, "test": 352}:
            raise ValueError("Unexpected manifest image identifiers or split sizes")
        val = manifest.query("split == 'val'")
        test = manifest.query("split == 'test'")
        vy, ty = val.target.to_numpy(), test.target.to_numpy()
        if set(vy) != {0, 1} or set(ty) != {0, 1}:
            raise ValueError("Both splits must contain binary targets")
        for i, (condition, title) in enumerate(zip(CONDITIONS, TITLES)):
            archive = baseline if i == 0 else gan
            operating_points, condition_scores = [], []
            for j, seed in enumerate(SEEDS):
                name = f"{condition}_seed{seed}"
                h = read_csv(archive, f"{condition}/history_seed{seed}.csv")
                row = reference.loc[condition, seed]
                best = int(row.selected_epoch)
                if (not np.array_equal(h.epoch, np.arange(1, len(h) + 1))
                        or len(h) != row.epochs_trained or best != h.val_loss.idxmin() + 1
                        or not np.array_equal(h.optimizer_updates, 33 * h.epoch)
                        or not np.isclose(h.loc[best - 1, "val_loss"], row.validation_loss)):
                    raise ValueError(f"{name}: history does not match the final-test reference")
                run_meta = json.loads(archive.read(f"{condition}/metrics_seed{seed}.json"))
                for key in ("split_fingerprint", "real_inputs_sha256", "initial_weights_sha256"):
                    if run_meta[key] != row[key]:
                        raise ValueError(f"{name}: {key} mismatch")
                original_digest = hashlib.sha256(archive.read(f"{condition}/{name}.keras")).digest()
                test_digest = hashlib.sha256(inputs.read(f"models/{name}.keras")).digest()
                if original_digest != test_digest:
                    raise ValueError(f"{name}: training and final-test checkpoint bytes differ")
                vp = ordered_scores(archive, f"{condition}/validation_predictions_seed{seed}.csv", val)
                tp = ordered_scores(final, f"{name}_predictions.csv", test)
                if not np.allclose(rates(vy, vp, 0.50), (row.malignant_sensitivity, row.specificity)):
                    raise ValueError(f"{name}: validation scores do not reproduce the archived rates")
                # Choose a threshold using validation only, then freeze it.
                cutoff = next(level for level in (*np.unique(vp), np.nextafter(vp.max(), np.inf))
                              if rates(vy, vp, level)[1] >= 0.80)
                operating_points.append((*rates(vy, vp, cutoff), *rates(ty, tp, cutoff)))
                condition_scores.append(tp)
                curves.append({"condition": condition, "seed": seed, "epochs_trained": len(h),
                               "selected_epoch": best, "first_validation_loss": float(h.val_loss.iloc[0]),
                               "best_validation_loss": float(h.val_loss.min()),
                               "last_validation_loss": float(h.val_loss.iloc[-1])})
                ax = axes[i, j]
                ax.plot(h.epoch, h.loss, color="#126782", label="Training")
                ax.plot(h.epoch, h.val_loss, color="#bd4a25", label="Validation")
                ax.scatter(best, h.val_loss.min(), facecolor="white", edgecolor="#bd4a25",
                           zorder=4, label="Selected checkpoint")
                if i == 0:
                    ax.set_title(f"Seed {seed}")
                if j == 0:
                    ax.set_ylabel(f"{title}\nLoss")
                if i == 2:
                    ax.set_xlabel("Epoch")
                ax.set(xticks=[1, 5, 10, 15, 20, 25], xlim=(1, 25))
                ax.grid(alpha=0.22)
                if i == j == 0:
                    ax.legend(loc="lower left", fontsize=8)
            threshold_summary[condition] = dict(zip(("validation_sensitivity", "validation_specificity",
                                                    "test_sensitivity", "test_specificity"),
                                                   np.mean(operating_points, axis=0).tolist()))
            all_scores.append(condition_scores)

    groups, keys = pd.factorize(test.group)
    n = len(keys)
    counts = np.random.default_rng(20261216).multinomial(n, np.full(n, 1 / n), size=10_000)
    weights = np.vstack([np.ones(len(test), dtype=counts.dtype), counts[:, groups]])
    if np.any(weights[:, ty == 0].sum(1) == 0) or np.any(weights[:, ty == 1].sum(1) == 0):
        raise ValueError("Bootstrap produced a single-class replicate")
    ba, auc = [], []
    for condition_scores in all_scores:
        ba_seeds, auc_seeds = [], []
        for scores in condition_scores:
            pred = scores >= 0.50
            tp = weights[:, (ty == 1) & pred].sum(1) / weights[:, ty == 1].sum(1)
            tn = weights[:, (ty == 0) & ~pred].sum(1) / weights[:, ty == 0].sum(1)
            ba_seeds.append((tp + tn) / 2)
            auc_seeds.append(weighted_auc(ty, scores, weights))
        ba.append(np.mean(ba_seeds, axis=0))
        auc.append(np.mean(auc_seeds, axis=0))
    pairs = (("gan_vs_real_only", 1, 0), ("combined_vs_gan", 2, 1))
    ba_comparisons = {name: contrast(ba, i, j) for name, i, j in pairs}
    raw = []
    for name, i, j in pairs:
        diff = ba[i] - ba[j]
        p = (1 + np.count_nonzero(np.abs(diff[1:] - diff[0]) >= abs(diff[0]))) / len(diff)
        raw.append((float(p), name))
    adjusted = 0.0
    for rank, (p, name) in enumerate(sorted(raw)):
        adjusted = max(adjusted, min(1.0, p * (len(pairs) - rank)))
        ba_comparisons[name]["centered_bootstrap_p_holm"] = adjusted
    summary = {
        "test_image_count": len(test), "recorded_test_group_count": n,
        "bootstrap_replicates": 10_000, "bootstrap_seed": 20261216,
        "validation_specificity_target": 0.80, "validation_selected_rates_means": threshold_summary,
        "balanced_accuracy_at_0_50": ba_comparisons,
        "roc_auc": {name: contrast(auc, i, j) for name, i, j in pairs},
        "training_history_summary": curves,
    }
    fig.suptitle("Training and validation loss for the matched CNN experiments")
    fig.savefig(output_dir / "matched_learning_curves.png", dpi=180)
    plt.close(fig)
    (output_dir / "review_aggregate_results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True, help="directory containing the four private archives")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive_dir, args.output_dir)
