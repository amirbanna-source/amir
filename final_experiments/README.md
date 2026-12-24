# Matched CNN experiments and exploratory thesis review

Completed nine validation-selected CNN runs and held-out evaluation on 352 real images (177 benign, 175 malignant or premalignant). The positive class includes actinic keratosis. Conditions: real_only, real_gan, real_gan_conventional; seeds 42, 43, 44. Both GAN conditions used the available 1,031-image synthetic pool (25 planned negative images unavailable). Test threshold 0.5; TensorFlow 2.20.0; RGB bilinear resize 128×128 and divide by 255; no retraining during evaluation.

## Test results (mean across three seeds)

| Metric | Baseline | GAN | GAN + conventional |
|---|---:|---:|---:|
| Accuracy | 0.605114 | 0.676136 | 0.620265 |
| Macro F1 | 0.531055 | 0.667608 | 0.575757 |
| Macro F1 SD | 0.165551 | 0.057770 | 0.138848 |
| Balanced accuracy | 0.605203 | 0.676524 | 0.621593 |
| Sensitivity | 0.620952 | 0.744762 | 0.855238 |
| Specificity | 0.589454 | 0.608286 | 0.387947 |
| ROC-AUC | 0.702846 | 0.735593 | 0.743793 |
| Average precision | 0.693651 | 0.700376 | 0.731509 |
| Log loss | 0.650709 | 0.634968 | 0.646064 |

GAN-only improved mean macro F1 by 0.136554 (13.66 percentage points). The primary table is unchanged. The separate historical conventional series used a different baseline and does not provide a matched conventional-only comparator.

## Reproduce the nine fits

The three [Kaggle notebooks](notebooks) document the sequence. Start with the [local split restoration guide](../artifacts/README.md). The first grouped folds use five outer folds and four inner folds with shuffle and seed 42, stratified by original diagnosis. Do not confuse this split seed with CNN training seeds 42–44 and generator seed 142.

1. For the real-only baseline, the archived baseline notebook prepares the project and calls the parent directory's `run_matched_cnn.py --baseline-only` with the image and output paths.
2. For the two GAN arms, use the [subset scripts](subset_1031) as a set. They match the three scripts in the private GAN subset input byte for byte. The subset notebook uses the private pack's existing real-only results, paired initial weights, manifest, and synthetic pool. The generic parent scripts expect the complete 1,056-file pool when invoked with a pool. They are unsuitable for reproducing the subset training.
3. For inference only, the final-test notebook uses the original dataset and private final-test input. It applies the nine validation-selected checkpoints at 0.50. It does not fit models.
4. For an independent check without a GPU, run the following commands at the repository root with the five ZIPs listed below. Use an empty output directory. The split check was tested with scikit-learn 1.8.0. Other dependencies are Python 3.11+, NumPy, pandas, Pillow and Matplotlib.

```bash
python final_experiments/restore_split.py
python final_experiments/audit_archives.py /path/to/private-archives /path/to/new-audit
```

[Held-out ROC](figures/test_roc.png) · [Validation ROC](figures/val_roc.png) · [Test confusion matrices](figures/test_confusion_matrices.png) · [Per-fit scores](verified_metrics.csv) · [Mean, SD and SE](test_statistics.csv)

The original [summary](test_summary_mean_sd.csv) has two header rows. Read it with `pd.read_csv(path, header=[0,1], index_col=0)`. The flat table includes sample standard deviations and standard errors. At seed 44 the real-only fit detected 4 of 175 positives. The combined fit misclassified 160 of 177 negatives. All fits contribute to the reported means.

The [generator record](generator_record.json) links the completed 2,000-kimg run to the synthetic pool through recorded checksums. The available backup at 680 kimg has a different checksum. The final generator weights were unavailable for independent byte verification. The archived synthetic subset is sufficient for the CNN training step. Recreating the synthetic images from the generator requires the matching final checkpoint.

## Exploratory thesis review

All nine fits used 1,056 image presentations and 33 optimizer updates per epoch. In the GAN arms, 528 presentations were real and 528 synthetic. The common 25-epoch cap and five-epoch early stopping did not make total updates equal: the runs trained for 13–25 epochs. Both real-only fits that reached 25 epochs selected epoch 25. Seed 44 improved little in all three conditions. The archived training and validation loss curves do not establish convergence. A separate historical 50-epoch diagnostic did not change the reported matched test scores.

Using 10,000 paired resamples of the 278 recorded test groups and averaging the three fitted seeds in each resample:

| Contrast | Balanced accuracy difference at 0.50 [95% interval] | ROC-AUC difference [95% interval] |
|---|---:|---:|
| GAN minus real-only | +7.13 pp [4.45, 9.80] | +0.033 [0.001, 0.064] |
| GAN + conventional minus GAN | −5.49 pp [−7.81, −3.25] | +0.008 [−0.011, 0.027] |

For balanced accuracy, the two exploratory Holm-adjusted centered-bootstrap p-values are below 0.001. The ROC-AUC intervals are exploratory and unadjusted. The intervals reflect sampling of the recorded test groups conditional on fixed fitted checkpoints, not uncertainty from retraining, missing patient-level linkage or external performance.

The exploratory operating-point analysis chose the lowest observed validation score cutoff reaching at least 80% validation specificity for each condition and seed. Cutoffs were applied to the held-out scores without adjustment. All nine achieved 80.4% validation specificity. On the held-out set, the mean rates were:

| Condition | Test sensitivity | Test specificity |
|---|---:|---:|
| Real only | 45.7% | 80.6% |
| Real + GAN | 51.0% | 80.2% |
| Real + GAN + conventional | 57.1% | 76.6% |

Realized test specificity was not matched; the last row cannot establish superior sensitivity at equal test specificity. These are exploratory analyses of previously evaluated data and do not establish a clinical cutoff or external validity. Synthetic image quality and near-duplicate checks remain limitations.

### Reproduce the review locally

```bash
python final_experiments/review_analysis.py --archive-dir /path/to/private-archives --output-dir /path/to/local-output
```

The script uses Python with NumPy, pandas and Matplotlib. It checks split membership and that the nine checkpoints in the original run archives match the final-test checkpoints. It writes one aggregate JSON file and a learning-curve plot. See the [verified aggregate results](review_aggregate_results.json). The four local inputs are the baseline results, GAN subset results, final-test input and final-test results ZIPs named below. No originals, model checkpoints, private archives, individual predictions or per-image outputs are distributed by this update.

## Historical conventional augmentation series

The conventional-only results below are a separate historical experiment. The pinned executed notebooks and the matched series used the same cohort and split membership (1,056 training, 353 validation, 352 test). The differing split fingerprints reflect line endings in serialization of the ordered image ID, label, group and split columns: CRLF `0339f080771817630bd0420c8dbef55b650000ecb9001718d1ec84e296487af2` (historical), LF `4c99045e3d79110b30123e26eccf05462793cf080ee9090d692a3774fc2d3333` (matched).

The same cohort does **not** make the historical scores a matched arm. The historical CNN used four max-pooling layers and flattening, while the matched CNN used three max-pooling layers and global average pooling. The historical augmented conditions used 66 training steps per epoch and checkpointed using validation data with augmented copies; its real-only baseline used 33 steps. The published historical screening accuracy used the separately evaluated, unaugmented validation images. In the matched CNN study, all conditions used 33 steps per epoch and unaugmented validation. Compare historical scores descriptively only; they do not establish whether conventional augmentation outperformed GAN.

The verified historical real-only and combined-conventional mean held-out balanced accuracies were **0.747684** and **0.762362**. These supersede the corresponding older draft values that did not reconcile with the pinned seed logs. Among the historical single-transform settings selected by mean validation accuracy, rotation had mean held-out balanced accuracy **0.798692**. The aggregate table reports the mean and standard error across the three fixed seeds, not confidence intervals. The separate 50-epoch diagnostic did not contribute to any of these test metrics.

Reproduce the [historical aggregate table](historical_conventional_metrics.csv) using the existing public notebooks pinned to commit `2b53930e7403c5bfcab3abe2db3ab1ccabb92761`. The standard-library script checks notebook SHA-256 digests and parses existing run summaries without executing notebooks or reading images.

```bash
python final_experiments/historical_conventional_review.py --output /path/to/historical_conventional_metrics.csv
```

With a local copy of the exact pinned notebooks, pass `--notebook-dir /path/to/notebooks` to skip downloading.

## Reproduction artifacts

The research team's private archive contains Matched_Baseline_Results.zip, Matched_GAN_Subset_Results.zip, Matched_Final_Test_Results.zip, Matched_Final_Test_Input.zip, Matched_GAN_Subset_Input.zip and the three corresponding Kaggle notebooks. The input archive contains evaluate.py, study_split.py, run_matched_cnn.py, matched_classifier.py, split manifest, validation reference and nine saved models. Attach the private final test input and original nodoubttome/skin-cancer9-classesisic Kaggle dataset; run the final test notebook with GPU and Internet. No model fitting is performed. Earlier repository workflows are retained as historical experiments, not necessarily the exact latest implementation. Raw images, model weights, individual predictions and private archive links are intentionally excluded from this public repository.

Source: Matched_Final_Test_Results.zip (test_summary_mean_sd.csv, test_results_per_seed.csv, protocol.json).
