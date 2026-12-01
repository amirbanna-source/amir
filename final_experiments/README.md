# Latest matched CNN experiments — 2026-12-01

Completed nine validation-selected CNN runs and held-out evaluation on 352 real images (177 benign, 175 malignant). Conditions: real_only, real_gan, real_gan_conventional; seeds 42, 43, 44. Both GAN conditions used the available 1,031-image synthetic pool (25 planned negative images unavailable). Test threshold 0.5; TensorFlow 2.20.0; RGB bilinear resize 128×128 and divide by 255; no retraining during evaluation.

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

GAN-only improved mean macro F1 by 0.136554 (13.66 percentage points). These are descriptive results, not evidence of statistical significance or external generalizability. Statistical analysis and methodological review remain pending. Synthetic image quality and near-duplicate checks remain limitations.

## Reproduction artifacts

The research team's private archive contains Matched_Baseline_Results.zip, Matched_GAN_Subset_Results.zip, Matched_Final_Test_Results.zip, Matched_Final_Test_Input.zip, Matched_GAN_Subset_Input.zip and the three corresponding Kaggle notebooks. The input archive contains evaluate.py, study_split.py, run_matched_cnn.py, matched_classifier.py, split manifest, validation reference and nine saved models. Attach the private final test input and original nodoubttome/skin-cancer9-classesisic Kaggle dataset; run the final test notebook with GPU and Internet. No model fitting is performed. Earlier repository workflows are retained as historical experiments, not necessarily the exact latest implementation. Raw images, model weights, individual predictions and private archive links are intentionally excluded from this public repository.

Source: Matched_Final_Test_Results.zip (test_summary_mean_sd.csv, test_results_per_seed.csv, protocol.json).
