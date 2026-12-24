# Notebooks

## Matched evaluation

Use the [matched CNN notebooks and reproduction guide](../final_experiments/README.md) for the nine reported fits. Notebooks 01–03 document the historical series. The original run logs remain pinned at commit `2b53930e7403c5bfcab3abe2db3ab1ccabb92761`. Corrections to the split metadata and the baseline configuration do not change the stored results.

## Earlier full-pool workflows

| Notebook | Full Linux/NVIDIA workflow |
| --- | --- |
| [14 — GAN](14_isic2019_real_plus_gan_local.ipynb) | Full StyleGAN2-ADA → synthetic pool → real + GAN CNN |
| [15 — GAN + conventional](15_isic2019_real_plus_gan_conventional_local.ipynb) | Reuse the same GAN/pool → CNN with conventional transformations |

See the [full-pool setup](../workflows/full_gan/START_HERE.md) for the earlier 1,056-file workflow.

## Historical runs

- [01 | Rebuild the grouped binary split](01_isic2019_binary_split.ipynb)
- [02 | CNN search and unaugmented baseline](02_isis2019_Cnn_creation_and_execution_on_unaugmented_dataset.ipynb)
- [03.0 | Combined augmentation](03.0_isic2019_conventional_augmentation.ipynb)
- Notebooks 03.1–03.6 cover brightness, contrast, crop, rotation, translation and zoom. The [historical summary](../final_experiments/historical_conventional_metrics.csv) uses the pinned logs.
- [Earlier notebook index](https://github.com/amirbanna-source/amir/blob/2b53930e7403c5bfcab3abe2db3ab1ccabb92761/notebooks/README.md)
