# Local study inputs

From the repository root, run `python final_experiments/restore_split.py`. This restores the original `artifacts/isic2019_binary_split.csv` from the archived baseline notebook without executing a training cell. It verifies the original bytes, membership, diagnosis mapping and group separation. A different existing file is never overwritten.

Alternatively, supply `--source /path/to/Matched_Final_Test_Input.zip` or `--source /path/to/Matched_GAN_Subset_Input.zip`. For a private training directory, use `--output /path/to/project/isic2019_binary_split.csv`. The two private inputs already include their exact manifest.

The original path column refers to a historical machine. The matched runner locates originals by image ID. For the historical notebooks, run 01 against your local images in a separate working copy to rebuild local paths. The membership check uses the sorted image ID, binary label, group and partition with LF line endings. Changes to path strings or line endings can change the file checksum without changing membership.

The full-pool workflow also requires its historical initialisations. Its launcher falls back to the pinned reference cache when local initialisations are missing. Those weights are separate from the matched experiments.
