# Skin lesion classification: augmentation for benign versus malignant and premalignant lesions

## Latest completed experiments — December 2026

The current matched CNN study and held-out test results are documented in [final_experiments](final_experiments/README.md). Nine trained models were evaluated on the same 352 real test images. The mean test macro F1 scores were 0.5311 (real only), 0.6676 (real + GAN), and 0.5758 (real + GAN + conventional augmentation). A [secondary exploratory review](final_experiments/README.md#exploratory-thesis-review) adds grouped bootstrap comparisons, the archived learning curves, and thresholds selected on validation scores. The findings are conditional on the fitted checkpoints and do not establish clinical readiness.

See the [original Kaggle notebooks](final_experiments/notebooks), [test results per seed](final_experiments/test_results_per_seed.csv), [summary statistics](final_experiments/test_summary_mean_sd.csv), [test protocol](final_experiments/protocol.json), [training configurations](final_experiments/configs), and [nine confusion matrices](final_experiments/confusion_matrices). Training scripts and the evaluation script are in the same folder. Original images, model weights, and individual-level predictions remain outside the public repository. The sections below identify which scripts produced the final results.

## Reproduce the reported comparison

- [Restore the split locally](artifacts/README.md) and [check the private archives](final_experiments/README.md#reproduce-the-nine-fits).
- View [test ROC curves](final_experiments/figures/test_roc.png), [validation ROC curves](final_experiments/figures/val_roc.png) and [all test confusion matrices](final_experiments/figures/test_confusion_matrices.png).
- The [subset training scripts](final_experiments/subset_1031) use the 1,031 verified synthetic files that were available. The [generator record](final_experiments/generator_record.json) identifies the checkpoint used to produce them.

## Historical routes and earlier study notes

The sections below preserve earlier protocols. Their cohort sizes, preliminary results and test status refer to their respective experiments. Follow the matched evaluation above for the final results.

### Earlier full-pool workflow

The [full StyleGAN2-ADA workflow](workflows/full_gan/START_HERE.md) plans 1,056 synthetic images. The [historical conventional notebooks](notebooks/README.md) use a different architecture and validation protocol. Their results are summarised separately in the [historical analysis](final_experiments/README.md#historical-conventional-augmentation-series).

Earlier studies and their original instructions remain available in the [archived README](https://github.com/amirbanna-source/amir/blob/2b53930e7403c5bfcab3abe2db3ab1ccabb92761/README.md). Research use only.
