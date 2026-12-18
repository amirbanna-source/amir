# Skin lesion classification: augmentation for benign versus malignant and premalignant lesions

## Latest completed experiments — December 2026

The current matched CNN study and held-out test results are documented in [final_experiments](final_experiments/README.md). Nine trained models were evaluated on the same 352 real test images. The mean test macro F1 scores were 0.5311 (real only), 0.6676 (real + GAN), and 0.5758 (real + GAN + conventional augmentation). A [secondary exploratory review](final_experiments/README.md#exploratory-thesis-review) adds grouped bootstrap comparisons, the archived learning curves, and thresholds selected on validation scores. The findings are conditional on the fitted checkpoints and do not establish clinical readiness.

See the [original Kaggle notebooks](final_experiments/notebooks), [test results per seed](final_experiments/test_results_per_seed.csv), [summary statistics](final_experiments/test_summary_mean_sd.csv), [test protocol](final_experiments/protocol.json), [training configurations](final_experiments/configs), and [nine confusion matrices](final_experiments/confusion_matrices). Training scripts and the evaluation script are in the same folder. Original images, model weights, and individual-level predictions remain outside the public repository. Earlier sections below describe historical execution routes and experiments, not the latest completed evaluation.

## Current execution route — source only

The complete [image-free workflow code](workflows/full_gan/START_HERE.md) is on GitHub. [Download the code-only ZIP](workflows/ISIC_Full_GAN_Workflows_Code_Only.zip).

Use [14 — GAN](notebooks/14_isic2019_real_plus_gan_local.ipynb) and [15 — GAN + conventional](notebooks/15_isic2019_real_plus_gan_conventional_local.ipynb), or the corresponding shell launchers. Both use the [verified binary manifest](artifacts/isic2019_binary_split.csv) with **1,056 training / 353 validation / 352 test images** and actinic keratosis included in the malignant/premalignant positive class. Supply the originals locally and run input preflight before allocating a GPU.

The two workflows share the full 2,000-kimg GAN and fixed class-matched pool. For a controlled comparison against the Adam 0.0001 GAN classifiers, use the matched real-only workflow described in the [setup guide](workflows/full_gan/START_HERE.md). Sandra's saved predictions match this validation split, and her archived configuration records Adam 0.001.

## Campus pilot handoff (11 November 2026)

The [campus pilot code and run instructions](handoff/stylegan_pilot/README.md) are available here. The complete `StyleGAN2ADA_Pilot_Ready.zip`, including training images, is shared separately with Sandra and must not be uploaded to GitHub. Extract that package and run `bash START_PILOT.sh` inside `StyleGAN2ADA_Pilot` on the campus Linux GPU machine. The 20-kimg training run has not yet been performed.

## Historical AK-excluded binary experiments (10 November 2026)

The verified binary subset contains **1,632 images**: **972 training / 329 validation / 331 test**. Original split membership is preserved. Class counts are 894 benign and 738 malignant. The same 324 images lack lesion IDs; patient IDs remain unavailable. The test set has not been evaluated.

The [binary methodology](docs/methodology.md) documents the earlier cohort. **Three binary baseline runs are complete.** Mean validation accuracy was 54.51%, macro F1 0.3548 and malignant sensitivity 0.22% at threshold 0.5. These checkpoints largely predict benign and require diagnosis before augmentation. See the [full binary results](docs/binary-baseline.md); all three checkpoints and validation evidence are [archived](artifacts/binary_baseline_all_artifacts.zip). The [GAN protocol](docs/gan-protocol-draft.md) is revised for two classes and remains a proposal. The project-plan scope change should be discussed with the supervisor.

Training-only [CNN diagnostics](docs/binary-training-diagnostics.md) are complete. On a fixed balanced 32-image training subset, reducing Adam LR from 0.001 to 0.0001 improved final training accuracy from 81.25% to 93.75% after 300 updates. Batch and initial gradient checks passed. These are subset training metrics, not validation improvements. The [three-seed lower-rate baseline](docs/binary-lower-lr-results.md) is complete. Adam0.0001 improved mean validation accuracy to **62.82%**, macro F1 to **0.6259**, and malignant sensitivity to **62.00%**, with specificity **63.50%**. Accuracy and macro F1 improved in every seed. All three models and evidence are archived; no test evaluation. The paired conventional-augmentation comparison is now complete. These are exploratory validation results.

Conventional augmentation is complete for all three matched seeds. Mean validation accuracy was **63.02%** versus **62.82%** without augmentation; macro F1 **0.6278** versus **0.6259**. Macro F1 improved in two seeds, but malignant sensitivity fell to **61.33%** and ROC-AUC decreased in every seed. This fixed candidate shows a small, mixed effect, not a clear general benefit. See the [full binary augmentation comparison](docs/binary-conventional-augmentation.md). Models, executed notebook, paired differences and original-diagnosis results are archived. The test set remains untouched.

The first conditional GAN feasibility pilot completed **5,000 steps** with seed 142 on 30 October 2026. Both final models were reloaded and all 972 audit-image hashes reproduced. **The generated images are unsuitable for CNN augmentation:** fixed grids show repeated structures and checkerboard artifacts, with weak visual class differentiation. This is a completed pilot requiring revision, not an augmentation benefit. All checkpoints, grids, models and the unfiltered pool are preserved in Kaggle Version 2 with outputs saved. See the [pilot results and verification](docs/binary-cgan-pilot-results.md). No downstream classifier training or test evaluation was performed.

The saved-generator [BatchNorm diagnostic](docs/gan-mode-diagnostic.md) is complete. Both modes still show collapse; the mode mismatch is a plausible contributor, not a proven cause. Following Amir's decision, further custom-GAN development is paused. The next candidate uses **NVIDIA's official StyleGAN2-ADA PyTorch implementation**, with source pinned and no project-specific GAN architecture. [Notebook 11](notebooks/11_isic2019_official_stylegan2ada.ipynb) and a training-only exporter are prepared; actual Kaggle/PyTorch compatibility, real-image export, dry run and training remain unexecuted. No pretrained dermoscopy weights are claimed. See the [transition protocol](docs/stylegan2ada-transition.md).

## Historical eight-class experiments

The following records describe the previous task. Their performance values are not binary results.

## Current status (29 September 2026)

- Audited the Kaggle [Skin Cancer ISIC dataset](https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic), matched image IDs to ISIC 2019 Training Ground Truth, and retained 1,761 verified unique images in eight classes.
- Built a lesion-grouped training/validation/test split (1,050/355/356 images).
- Trained a CNN without augmentation. The original exploratory run selected epoch 11 (validation loss 1.6795, accuracy 28.17%) before its Kaggle checkpoint was lost after a session reset.
- Recreated the split and retrained the baseline in Kaggle. The new checkpoint selected epoch 24 by minimum validation loss **1.5410**. On 355 validation images, its accuracy is **41.41%**, macro F1 **0.4063**, and balanced accuracy **0.4611**. See [per-class results](docs/baseline.md).
- Saved the recovered [model checkpoint, split, and validation outputs](artifacts/). The **held-out test set has not been evaluated**.
- The [archived exploratory Kaggle notebook](notebooks/01_isic2019_audit_split_baseline.ipynb) records the earlier audit and run. The [recovered rerun notebook](notebooks/02_isic2019_baseline_rerun_validation.ipynb) preserves the baseline evaluation; the [Kaggle notebook](https://www.kaggle.com/code/amirsalahk/notebooke017076bfb/edit), saved as Version 1.

- Completed the first conventional augmentation run on the identical split: validation accuracy **29.01%**, macro F1 **0.2576**, balanced accuracy **0.3365**. The checkpoint selected epoch 12 by validation loss **1.6548**; early stopping ended training at epoch 17. This run scored below the baseline; the paired multi-seed comparison below is now complete. See [experiment report](docs/conventional-augmentation.md) and [executed notebook](notebooks/03_isic2019_conventional_augmentation.ipynb).

## Documentation

| File | Contents |
| --- | --- |
| [Data audit](docs/data-audit.md) | Duplicate/conflicting labels, official matching, and limitations |
| [Methodology](docs/methodology.md) | Verified subset, split, preprocessing, planned comparison, metrics |
| [Baseline](docs/baseline.md) | CNN setup and both training runs, validation metrics |
| [Conventional augmentation](docs/conventional-augmentation.md) | Protocol, validation comparison, per-class results and next step |
| [Artifacts](artifacts/README.md) | Recovered model, split, and validation outputs |
| [Reproduction and next steps](docs/reproduction.md) | Inputs, saved outputs, and work remaining |

## Data and scope

The original Kaggle folders are **not** used as experimental labels or as the final train/test split. Their copies can overlap and some image IDs occur with contradictory folder labels. Official labels come from the [ISIC 2019 challenge ground truth](https://challenge.isic-archive.com/data/#2019); lesion IDs come from its training metadata. Only image IDs matched to that ground truth were retained.

The project's initial proposal described nine classes. The verified subset currently has **eight classes**: AK, BCC, BKL, DF, MEL, NV, SCC, and VASC. This scope change remains to be discussed with the supervisor before finalizing the study design.

## Repository boundaries

Raw images and uploaded source CSV datasets are not included here. The archived notebook retains historical failed and restarted cells, so it is not a clean `Run All` workflow. The recovered split CSV contains Kaggle mount paths and may need path repair on a different mount. See [reproduction notes](docs/reproduction.md) before rerunning.

Research use only; this model is not a clinical diagnostic tool.

## Paired three-seed comparison

Completed six controlled runs (seeds 42, 43, 44). Mean validation accuracy: no augmentation **34.46%** versus conventional augmentation **36.62%**. Mean macro F1: **0.3156** versus **0.3477**. Augmentation improved macro F1 in two of three pairs; these preliminary results show substantial seed variation. Earlier exploratory runs are analyzed separately. All six checkpoints and run evidence are preserved. The test set remains untouched.

See [full paired study results](docs/paired-seed-study.md) and [executed notebook](notebooks/04_isic2019_paired_seed_study.ipynb).
