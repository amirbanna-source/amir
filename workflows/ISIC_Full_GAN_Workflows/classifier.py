"""Local classifier comparisons. Importing definitions never trains a model."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
import os
import tempfile
import gc

SPLIT_SHA_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "frozen_binary_split.csv"
)

SPLIT_SHA = hashlib.sha256(
    pd.read_csv(SPLIT_SHA_PATH)[
        ["image_id", "label", "group", "split"]
    ]
    .sort_values("image_id")
    .to_csv(index=False)
    .encode()
).hexdigest()
MAPPING = {
    **dict.fromkeys(['NV', 'BKL', 'DF', 'VASC'], 0),
    **dict.fromkeys(['MEL', 'BCC', 'SCC', 'AK'], 1)
}

# ============================================================
# CNN ARCHITECTURE AND INITIALIZATION BASELINE
# ============================================================

SEEDS = [42, 43, 44]

FILTERS = (32, 64, 128, 256)
KERNEL_SIZE = 5
DENSE_UNITS = 128
DROPOUT_RATE = 0.45

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HASH_MANIFEST = DATA_DIR / "initial_weights_hashes_5x5.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_reference_cnn(
    filters=FILTERS,
    kernel_size=KERNEL_SIZE,
    dense_units=DENSE_UNITS,
    dropout_rate=DROPOUT_RATE
):
    return tf.keras.Sequential([
        tf.keras.Input((128, 128, 3)),

        tf.keras.layers.Conv2D(
            filters[0], kernel_size,
            padding="same", activation="relu"
        ),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(
            filters[1], kernel_size,
            padding="same", activation="relu"
        ),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(
            filters[2], kernel_size,
            padding="same", activation="relu"
        ),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(
            filters[3], kernel_size,
            padding="same", activation="relu"
        ),

        tf.keras.layers.GlobalAveragePooling2D(),

        tf.keras.layers.Dense(
            dense_units, activation="relu"
        ),

        tf.keras.layers.Dropout(
            dropout_rate, seed=12345
        ),

        tf.keras.layers.Dense(1, activation="sigmoid")
    ])


def calculate_initialization_hash(model):
    return hashlib.sha256(
        b"".join(w.tobytes() for w in model.get_weights())
    ).hexdigest()



def generate_initial_weights():
    """Generate and save a fresh 5x5 baseline for all seeds."""

    hashes = {}

    expected_shapes = [
        (5, 5, 3, 32),
        (5, 5, 32, 64),
        (5, 5, 64, 128),
        (5, 5, 128, 256)
    ]

    for seed in SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)

        model = build_reference_cnn()
        weights = model.get_weights()

        for index, expected in zip([0, 2, 4, 6], expected_shapes):
            require(
                weights[index].shape == expected,
                f"Unexpected 5x5 kernel shape for seed {seed}"
            )

        output_path = DATA_DIR / f"initial_weights_5x5_seed{seed}.npz"

        np.savez_compressed(output_path, *weights)

        hashes[str(seed)] = calculate_initialization_hash(model)

        print(f"Generated seed {seed}: {weights[0].shape}")

    HASH_MANIFEST.write_text(json.dumps(hashes, indent=2))

    tf.keras.backend.clear_session()

    print("5x5 initialization baseline generated.")

    return hashes


def load_initial_hashes():
    require(
        HASH_MANIFEST.is_file(),
        "Missing 5x5 initialization manifest."
    )

    hashes = json.loads(HASH_MANIFEST.read_text())

    require(
        set(hashes) == {str(s) for s in SEEDS},
        "Incorrect initialization seeds."
    )

    return {int(seed): digest for seed, digest in hashes.items()}


def load_reference_weights(model, seed):

    path = DATA_DIR / f"initial_weights_5x5_seed{seed}.npz"

    require(path.is_file(), f"Missing weights: {path}")

    with np.load(path, allow_pickle=False) as arrays:
        weights = [
            arrays[f"arr_{i}"]
            for i in range(len(arrays.files))
        ]

    expected_shapes = [
        tuple(w.shape) for w in model.get_weights()
    ]

    actual_shapes = [
        tuple(w.shape) for w in weights
    ]

    require(
        actual_shapes == expected_shapes,
        f"Architecture mismatch for seed {seed}."
    )

    model.set_weights(weights)

    digest = calculate_initialization_hash(model)

    require(
        digest == INITIAL_HASHES[seed],
        f"SHA256 mismatch for seed {seed}."
    )

    return digest



def initialize_5x5_baseline():
    """
    Verify the existing 5x5 initialization baseline.
    Regenerate it automatically if missing or incompatible.
    No external script or notebook step is required.
    """

    import gc

    valid = HASH_MANIFEST.is_file()

    if valid:
        try:
            hashes = json.loads(HASH_MANIFEST.read_text())

            if set(hashes) != {str(s) for s in SEEDS}:
                valid = False

            for seed in SEEDS:
                if not valid:
                    break

                path = DATA_DIR / f"initial_weights_5x5_seed{seed}.npz"

                if not path.is_file():
                    valid = False
                    break

                with np.load(path, allow_pickle=False) as arrays:
                    weights = [
                        arrays[f"arr_{i}"]
                        for i in range(len(arrays.files))
                    ]

                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(seed)

                model = build_reference_cnn()

                expected = [
                    tuple(w.shape) for w in model.get_weights()
                ]

                actual = [
                    tuple(w.shape) for w in weights
                ]

                if actual != expected:
                    valid = False
                    del model
                    break

                model.set_weights(weights)

                digest = calculate_initialization_hash(model)

                if digest != hashes[str(seed)]:
                    valid = False

                del model
                tf.keras.backend.clear_session()
                gc.collect()

        except Exception as error:
            print("Baseline verification failed:", repr(error))
            valid = False

    if valid:
        print("Existing 5x5 initialization baseline verified.")
        return {int(k): v for k, v in hashes.items()}

    print("\n5x5 initialization baseline missing or incompatible.")
    print("Generating a replacement baseline...\n")

    hashes = {}
    temporary_files = {}
    try:
        for seed in SEEDS:

            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)

            model = build_reference_cnn()
            weights = model.get_weights()

            expected_shapes = [
                (5, 5, 3, 32),
                (5, 5, 32, 64),
                (5, 5, 64, 128),
                (5, 5, 128, 256)
            ]

            for index, expected in zip(
                [0, 2, 4, 6], expected_shapes
            ):
                require(
                    weights[index].shape == expected,
                    f"Incorrect kernel shape for seed {seed}"
                )

            digest = calculate_initialization_hash(model)
            hashes[str(seed)] = digest

            fd, temporary_path = tempfile.mkstemp(
                suffix=".npz",
                dir=DATA_DIR
            )
            os.close(fd)

            temporary_path = Path(temporary_path)

            np.savez_compressed(
                temporary_path,
                *weights
            )

            temporary_files[seed] = temporary_path

            print(f"Generated seed {seed}: {weights[0].shape}")

            del model
            tf.keras.backend.clear_session()
            gc.collect()

        # Save the manifest to a temporary file.
        fd, manifest_temp = tempfile.mkstemp(
            suffix=".json",
            dir=DATA_DIR
        )
        os.close(fd)

        manifest_temp = Path(manifest_temp)

        manifest_temp.write_text(
            json.dumps(hashes, indent=2)
        )

        
        # Replace existing files with rollback if replacement fails.
        backups = {}
        replaced = []
        manifest_backup = None

        try:
            for seed in SEEDS:
                destination = (DATA_DIR / f"initial_weights_5x5_seed{seed}.npz")

                if destination.exists():
                    backup = DATA_DIR / f"backup_5x5_seed{seed}.npz"
                    os.replace(destination, backup)
                    backups[destination] = backup

                os.replace(temporary_files[seed], destination)
                replaced.append(destination)

            if HASH_MANIFEST.exists():
                manifest_backup = DATA_DIR / "backup_hash_manifest.json"
                os.replace(HASH_MANIFEST, manifest_backup)

            os.replace(manifest_temp, HASH_MANIFEST)

        except Exception:
            # Remove partially installed replacement files.
            for destination in replaced:
                destination.unlink(missing_ok=True)

            # Restore original weight files.
            for destination, backup in backups.items():
                if backup.exists():
                    os.replace(backup, destination)

            # Restore original manifest.
            if manifest_backup and manifest_backup.exists():
                os.replace(manifest_backup, HASH_MANIFEST)

            raise

        finally:
            # Remove leftover temporary files.
            for path in temporary_files.values():
                if path.exists():
                    path.unlink()

            if manifest_temp.exists():
                manifest_temp.unlink()

                # Delete backups only after successful installation.
        for backup in backups.values():
            if backup.exists():
                backup.unlink()

        if manifest_backup and manifest_backup.exists():
            manifest_backup.unlink()

        return {
            int(seed): digest
            for seed, digest in hashes.items()
        }

    except Exception:
        # Clean up temporary files if generation or installation fails.
        for path in temporary_files.values():
            if path.exists():
                path.unlink()

        raise


INITIAL_HASHES = initialize_5x5_baseline()


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pixel_hash(path):
    with Image.open(path) as image:
        require(image.mode == 'RGB' and image.size == (128, 128), 'Synthetic images must be RGB128 PNG files')
        return hashlib.sha256(np.asarray(image, dtype=np.uint8).tobytes()).hexdigest()


def prepare_inputs(manifest_path, real_root, pool_manifest_path, review_path):
    """Validate metadata first; resolve/decode only real train and validation images."""
    manifest_path, real_root = Path(manifest_path), Path(real_root)
    pool_manifest_path, review_path = Path(pool_manifest_path), Path(review_path)
    require(manifest_path.is_file(), 'Missing frozen binary split CSV')
    frame = pd.read_csv(manifest_path)
    needed = {'image_id', 'label', 'group', 'split', 'target', 'original_label'}
    require(needed <= set(frame), 'Frozen manifest lacks required columns')
    fingerprint = hashlib.sha256(frame[['image_id', 'label', 'group', 'split']].sort_values('image_id').to_csv(index=False).encode()).hexdigest()
    require(fingerprint == SPLIT_SHA ,'Frozen split fingerprint differs')
    require(len(frame) == 1632 and frame.image_id.is_unique, 'Wrong binary cohort')
    require(frame.groupby('group').split.nunique().max() == 1, 'Groups overlap splits')
    require(frame.original_label.map(MAPPING).equals(frame.target), 'Binary targets differ from original diagnoses')
    require(frame.groupby('split').size().to_dict() == {'test': 331, 'train': 972, 'val': 329}, 'Split counts differ')
    train = frame[frame.split == 'train'].copy().sort_values('image_id').reset_index(drop=True)
    val = frame[frame.split == 'val'].copy().sort_values('image_id').reset_index(drop=True)
    test = frame[frame.split == 'test'].copy().sort_values('image_id').reset_index(drop=True)
    require(train.target.value_counts().to_dict() == {0: 530, 1: 442}, 'Training class counts differ')
    require(val.target.value_counts().to_dict() == {0: 179, 1: 150}, 'Validation class counts differ')

    require(pool_manifest_path.is_file() and review_path.is_file(), 'Generated pool and its automatic provenance record are required')
    review = json.loads(review_path.read_text())
    require(review.get('generator_type') == 'official_stylegan2ada', 'Old custom GAN pool is not accepted')
    require(review.get('split_fingerprint') == SPLIT_SHA, 'Generator training split differs')
    require(review.get('validation_test_images_used') is False, 'Generator held-out-data exclusion must be recorded')
    checkpoint_sha = review.get('generator_checkpoint_sha256', '')
    require(isinstance(checkpoint_sha, str) and len(checkpoint_sha) == 64 and all(c in '0123456789abcdef' for c in checkpoint_sha), 'Missing generator checkpoint SHA256')
    require(review.get('pool_manifest_sha256') == sha256_file(pool_manifest_path), 'Pool manifest hash differs from recorded pool')
    pool = pd.read_csv(pool_manifest_path)
    require({'sample_id', 'path', 'target', 'seed', 'pixel_sha256'} <= set(pool), 'Synthetic manifest columns are incomplete')
    require(len(pool) == 972 and pool.sample_id.is_unique, 'Need a fixed 972-image synthetic pool with unique sample IDs')
    require(pool.target.value_counts().to_dict() == {0: 530, 1: 442}, 'Synthetic pool must contain 530 benign-requested and 442 malignant-requested images')
    require(not pool.duplicated(['target', 'seed']).any(), 'Repeated class/seed in synthetic pool')
    require(not set(pool.sample_id.astype(str)) & set(frame.image_id.astype(str)), 'Synthetic IDs overlap real IDs')
    require(pool.pixel_sha256.is_unique, 'Exact duplicated synthetic outputs; review the pool')
    pool = pool.sort_values('sample_id').reset_index(drop=True)
    resolved = []
    for row in pool.itertuples():
        relative = Path(str(row.path))
        require(not relative.is_absolute() and '..' not in relative.parts, 'Synthetic paths must stay relative to the pool manifest folder')
        path = (pool_manifest_path.parent / relative).resolve()
        require(path.is_relative_to(pool_manifest_path.parent.resolve()), 'Synthetic path escapes pool folder')
        require(path.suffix.lower() == '.png' and path.is_file(), 'Synthetic PNG is missing')
        require(pixel_hash(path) == row.pixel_sha256, 'Synthetic image pixels differ from recorded manifest')
        resolved.append(str(path))
    require(len(set(resolved)) == 972, 'Synthetic file paths repeat')
    pool['path'] = resolved
    pool['image_id'] = pool.sample_id.astype(str)

    for part in (train, val, test):
        part['image_id'] = part.image_id.astype(str).str.upper()

    wanted = set(train.image_id) | set(val.image_id) | set(test.image_id)
    require(real_root.is_dir(), 'Real-image root is missing')
    candidates = {}
    # Filenames are inventoried; test-image CONTENT is never read.
    for path in sorted(real_root.rglob('*')):
        if path.suffix.lower() in {'.png', '.jpg', '.jpeg'} and path.stem.upper() in wanted:
            candidates.setdefault(path.stem.upper(), []).append(path)
    require(set(candidates) == wanted, 'Some real training/validation images are missing from REAL_IMAGE_ROOT')
    real_paths = {}
    train_val_ids = set(train.image_id) | set(val.image_id)

    for image_id, copies in candidates.items():
        if len(copies) > 1:
            if image_id in train_val_ids:
                require(
                    len({sha256_file(p) for p in copies}) == 1,
                    'Conflicting file copies for a real image ID')
            else:
                require(False,'Multiple test-image copies found; resolve without reading test contents')

        # Decode training and validation images only.
        # Test images are resolved but their contents are not read.
        if image_id in train_val_ids:
            with Image.open(copies[0]) as im:
                require(im.mode == 'RGB', 'Real image is not RGB')
                im.load()

        real_paths[image_id] = str(copies[0].resolve())
    for part in (train, val, test):
        part['path'] = part.image_id.map(real_paths)
    train['source'], pool['source'] = 'real', 'synthetic'
    provenance = dict(split_fingerprint=fingerprint, pool_manifest_sha256=sha256_file(pool_manifest_path),
                      pool_provenance_sha256=sha256_file(review_path), generator_checkpoint_sha256=checkpoint_sha,
                      test_image_content_read=False, synthetic_labels='requested conditions, not clinically verified', quality_review='not assessed by automated execution', memorization_review='exact duplicates only; near-copy review not performed')
    return train, val, test, pool, provenance


def epoch_schedule(train, pool, seed, epoch):
    """Exactly 486 real + 486 synthetic, with each source containing 265/221 labels."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), 7361]))
    chosen = []
    for part in (train, pool):
        for target, count in [(0, 265), (1, 221)]:
            subset = part[part.target == target]
            chosen.append(subset.iloc[rng.choice(len(subset), count, replace=False)])
    selected = pd.concat(chosen, ignore_index=True)
    return selected.iloc[rng.permutation(972)].reset_index(drop=True)


def run_experiment(train, val, test, pool, provenance, output, conventional):

    require(
        INITIAL_HASHES is not None,
        "Missing initialization baseline. "
        "Run generate_initial_weights() first."
    )

    import gc
    import platform
    import subprocess
    import sys

    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        balanced_accuracy_score,
        confusion_matrix,
        roc_auc_score,
        average_precision_score,
        classification_report
    )

    tensorflow_version = tf.__version__
    print("TensorFlow version:", tensorflow_version)

    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    condition = 'real_gan_conventional' if conventional else 'real_gan'
    # Best CNN hyperparameters
    # Best hyperparameters obtained from hyperparameter tuning
    CNN_CONFIG = {
        "filters": (32, 64, 128, 256),
        "kernel_size": 5,
        "dense_units": 128,
        "dropout_rate": 0.45,
        "learning_rate": 0.0001,
        "batch_size": 32,
        "max_epochs": 25,
        "patience": 5,
    }

    # Calculate fixed class weights from the combined real + synthetic pool
    classes = np.array([0, 1])

    y_train_combined = np.concatenate([
        train["target"].to_numpy(dtype=np.int32),
        pool["target"].to_numpy(dtype=np.int32)
    ])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train_combined
    )

    class_weights = {
        int(cls): float(weight)
        for cls, weight in zip(classes, weights)
    }

    print("Class weights:", class_weights)

    config = dict(
        condition=condition,
        **provenance,
        seeds=[42, 43, 44],
        tensorflow=tf.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        pandas=pd.__version__,
        devices=[d.device_type for d in tf.config.list_physical_devices()],
        hyperparameters=CNN_CONFIG.copy(),
        steps_per_epoch=31,
        real_per_epoch=486,
        synthetic_per_epoch=486,
        threshold=0.5,
        augmentation=dict(
            enabled=bool(conventional),
            transformations=[
                'RandomFlip(horizontal_and_vertical)',
                'RandomRotation(0.05)',
                'RandomZoom(0.10, fill_mode=reflect)',
                'RandomTranslation(height_factor=0.10, width_factor=0.10)',
                'RandomCrop(height=110, width=110)',
                'Resizing(128, 128)',
                'RandomBrightness(0.15, value_range=(0, 1))',
                'RandomContrast(0.15)'
            ],
            fill_mode='reflect'
        ),
        class_weights=class_weights,
        test_evaluated=False,
        status='started',
        note='Fixed presentation/update ceiling; half of real presentations are replaced with synthetic images.'
    )
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    (out / 'pip_freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))

    def load_image(path, target):
        x = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        x.set_shape([None, None, 3])
        return tf.cast(tf.image.resize(x, [128, 128]), tf.float32) / 255., target

    def dataset(part):
        ds = tf.data.Dataset.from_tensor_slices((part.path.astype(str).to_numpy(), part.target.to_numpy('int32')))
        ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        opts = tf.data.Options()
        opts.experimental_deterministic = True
        return (ds.with_options(opts).batch(CNN_CONFIG["batch_size"]).prefetch(tf.data.AUTOTUNE))


    results = []
    try:
        for seed in [42, 43, 44]:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)

            model = build_reference_cnn()

            load_reference_weights(model, seed)

            init_hash = hashlib.sha256(
                b''.join(w.tobytes() for w in model.get_weights())
            ).hexdigest()

            require(
                init_hash == INITIAL_HASHES[seed],
                f'Initialization differs for seed {seed}'
            )

            np.savez_compressed(
                out / f'initial_weights_seed{seed}.npz',
                *model.get_weights()
            )

            require(
                calculate_initialization_hash(model) == INITIAL_HASHES[seed],
                'Initialization differs from archived baseline.'
            )
            model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=CNN_CONFIG["learning_rate"]),loss='binary_crossentropy',metrics=['accuracy'])
            aug = None
            if conventional:
                aug = tf.keras.Sequential([
                    tf.keras.layers.RandomFlip(
                        "horizontal_and_vertical", seed=seed
                    ),

                    tf.keras.layers.RandomRotation(
                        0.05, fill_mode="reflect", seed=seed + 1
                    ),

                    tf.keras.layers.RandomZoom(
                        0.10, fill_mode="reflect", seed=seed + 2
                    ),

                    tf.keras.layers.RandomTranslation(
                        height_factor=0.10,
                        width_factor=0.10,
                        fill_mode="reflect",
                        seed=seed + 3
                    ),

                    tf.keras.layers.RandomCrop(
                        height=110, width=110, seed=seed + 4
                    ),

                    tf.keras.layers.Resizing(128, 128),

                    tf.keras.layers.RandomBrightness(
                        0.15, value_range=(0, 1), seed=seed + 5
                    ),

                    tf.keras.layers.RandomContrast(
                        0.15, seed=seed + 6
                    )
                ])

        
            validation = dataset(val)
            history, best_loss, wait = [], float('inf'), 0
            checkpoint = out / f'{condition}_seed{seed}.keras'
            for epoch in range(CNN_CONFIG["max_epochs"]):
                schedule = epoch_schedule(train, pool, seed, epoch)
                schedule[['image_id', 'target', 'source']].to_csv(out / f'schedule_seed{seed}_epoch{epoch+1:02d}.csv', index=False)
                training = dataset(schedule)
                if aug is not None:
                    training = training.map(lambda x,y: (aug(x, training=True),y), num_parallel_calls=1, deterministic=True)
                # One epoch per call preserves model/optimizer/augmentation state.
                h = model.fit(training, validation_data=validation, initial_epoch=epoch, epochs=epoch+1,
                              class_weight=class_weights, verbose=2)
                record = {k: float(v[0]) for k,v in h.history.items()}
                require(np.isfinite(list(record.values())).all(), 'Non-finite training or validation metric')
                record.update(epoch=epoch + 1,optimizer_updates=int(model.optimizer.iterations.numpy()))
                history.append(record)
                pd.DataFrame(history).to_csv(out / f'history_seed{seed}.csv', index=False)
                if record['val_loss'] < best_loss:
                    best_loss, selected_epoch, wait = record['val_loss'], epoch+1, 0
                    model.save(checkpoint)
                else:
                    wait += 1
                    if wait >= CNN_CONFIG["patience"]:
                        break
            
            best = tf.keras.models.load_model(checkpoint)

            # Evaluate the three datasets only after model selection.
            # Training ROC uses the original real training cohort.
            training_eval = dataset(train)
            validation = dataset(val)
            testing = dataset(test)

            train_score = best.predict(training_eval, verbose=0).reshape(-1)
            val_score = best.predict(validation, verbose=0).reshape(-1)
            test_score = best.predict(testing, verbose=0).reshape(-1)
            config['test_evaluated'] = True

            y_train = train.target.to_numpy('int32')
            y_val = val.target.to_numpy('int32')
            y_test = test.target.to_numpy('int32')

            train_pred = (train_score >= 0.5).astype('int32')
            val_pred = (val_score >= 0.5).astype('int32')
            test_pred = (test_score >= 0.5).astype('int32')

            # ------------------------------------------------
            # 1. Validation confusion matrix PNG
            # ------------------------------------------------
            cm_val = confusion_matrix(y_val, val_pred, labels=[0, 1])

            fig, ax = plt.subplots(figsize=(6, 5))
            ConfusionMatrixDisplay(
                cm_val,
                display_labels=['Benign', 'Malignant']
            ).plot(ax=ax, cmap='Blues', values_format='d')

            ax.set_title(f'Validation Confusion Matrix - Seed {seed}')
            fig.tight_layout()
            fig.savefig(out / f'validation_confusion_matrix_seed{seed}.png',
                        dpi=300, bbox_inches='tight')
            plt.close(fig)

            # ------------------------------------------------
            # 2. Testing confusion matrix PNG
            # ------------------------------------------------
            cm_test = confusion_matrix(y_test, test_pred, labels=[0, 1])

            fig, ax = plt.subplots(figsize=(6, 5))
            ConfusionMatrixDisplay(
                cm_test,
                display_labels=['Benign', 'Malignant']
            ).plot(ax=ax, cmap='Blues', values_format='d')

            ax.set_title(f'Test Confusion Matrix - Seed {seed}')
            fig.tight_layout()
            fig.savefig(out / f'test_confusion_matrix_seed{seed}.png',
                        dpi=300, bbox_inches='tight')
            plt.close(fig)

            # ------------------------------------------------
            # 3. Combined ROC curve PNG
            # ------------------------------------------------
            fig, ax = plt.subplots(figsize=(8, 7))

            roc_datasets = [
                ('Training', y_train, train_score, 'blue'),
                ('Validation', y_val, val_score, 'orange'),
                ('Testing', y_test, test_score, 'green')
            ]

            for name, labels, scores, color in roc_datasets:
                fpr, tpr, _ = roc_curve(labels, scores)
                roc_auc = auc(fpr, tpr)

                ax.plot(
                    fpr, tpr,
                    color=color,
                    linewidth=2,
                    label=f'{name} (AUC = {roc_auc:.3f})'
                )

            ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random classifier')

            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1.02])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'ROC Curves - Seed {seed}')
            ax.legend(loc='lower right')
            ax.grid(alpha=0.3)

            fig.tight_layout()
            fig.savefig(out / f'roc_curves_seed{seed}.png',
                        dpi=300, bbox_inches='tight')
            plt.close(fig)

            # Use validation predictions for validation metrics
            score = val_score
            y = y_val
            pred = val_pred
            cm = cm_val
            
            
            tn, fp, fn, tp = cm_val.ravel()
            tn_test, fp_test, fn_test, tp_test = cm_test.ravel()

            row = dict(
                seed=seed,
                condition=condition,
                epochs_trained=len(history),
                selected_epoch=selected_epoch,
                optimizer_updates=int(best.optimizer.iterations.numpy()),
                validation_loss=best_loss,

                # Validation metrics
                accuracy=float(accuracy_score(y_val, val_pred)),
                macro_f1=float(f1_score(y_val, val_pred, labels=[0,1],
                                        average='macro', zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(y_val, val_pred)),
                malignant_sensitivity=float(tp / (tp + fn)),
                specificity=float(tn / (tn + fp)),
                roc_auc=float(roc_auc_score(y_val, val_score)),
                average_precision=float(average_precision_score(y_val, val_score)),

                # Test metrics
                test_accuracy=float(accuracy_score(y_test, test_pred)),
                test_macro_f1=float(f1_score(y_test, test_pred, labels=[0,1],
                                            average='macro', zero_division=0)),
                test_balanced_accuracy=float(balanced_accuracy_score(y_test, test_pred)),
                test_malignant_sensitivity=float(tp_test / (tp_test + fn_test)),
                test_specificity=float(tn_test / (tn_test + fp_test)),
                test_roc_auc=float(roc_auc_score(y_test, test_score)),
                test_average_precision=float(average_precision_score(y_test, test_score)),

                threshold=0.5,
                initial_weights_sha256=init_hash,
                **provenance,
                test_evaluated=True
            )

            classification_report_validation = classification_report(
                y_val,
                val_pred,
                labels=[0, 1],
                target_names=['benign', 'malignant'],
                output_dict=True,
                zero_division=0
            )

            classification_report_test = classification_report(
                y_test,
                test_pred,
                labels=[0, 1],
                target_names=['benign', 'malignant'],
                output_dict=True,
                zero_division=0
            )

            metrics_output = dict(
                **row,
                classification_report_validation=classification_report_validation,
                classification_report_test=classification_report_test
            )

            (out / f'metrics_seed{seed}.json').write_text(
                json.dumps(metrics_output, indent=2)
            )
            
            # Save validation predictions
            predictions = val[
                ['image_id', 'original_label', 'label', 'group']
            ].copy()

            predictions['malignant_probability'] = val_score
            predictions['prediction'] = val_pred

            predictions.to_csv(
                out / f'validation_predictions_seed{seed}.csv',
                index=False
            )

            # Save test predictions
            test_predictions = test[
                ['image_id', 'original_label', 'label', 'group']
            ].copy()

            test_predictions['malignant_probability'] = test_score
            test_predictions['prediction'] = test_pred

            test_predictions.to_csv(
                out / f'test_predictions_seed{seed}.csv',
                index=False
            )

            pd.DataFrame(cm,index=['benign','malignant'],columns=['benign','malignant']).to_csv(out / f'validation_confusion_matrix_seed{seed}.csv')
            pd.DataFrame(
                cm_test,
                index=['benign', 'malignant'],
                columns=['benign', 'malignant']).to_csv(
                out / f'test_confusion_matrix_seed{seed}.csv')
            results.append(row)
            pd.DataFrame(results).to_csv(out / 'results.csv', index=False)
            del model, best, training, training_eval
            del validation, testing, aug

            tf.keras.backend.clear_session()
            gc.collect()
        config['status'] = 'complete'
    except BaseException as error:
        config.update(status='failed', error=repr(error))
        raise
    finally:
        (out / 'config.json').write_text(json.dumps(config, indent=2))
    print('COMPLETE:', out.resolve())
    return pd.DataFrame(results)


if __name__ == "__main__":
    print("Local classifier comparison module.")
    print("Importing this file does not train a model.")
    print("Initialization baseline available:", INITIAL_HASHES is not None)
