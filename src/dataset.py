"""
Keras ImageDataGenerator pipelines for train / val / test splits.
Normalization matches training: pixel values rescaled to [0, 1].
CLASS_ORDER fixes Keras's default alphabetical index assignment so that
index 0 = No DR, index 1 = Mild, ..., index 4 = Proliferative DR.
"""

from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator

TRAIN_DIR = Path("data/train")
VAL_DIR   = Path("data/val")
TEST_DIR  = Path("data/test")

IMAGE_SIZE  = (224, 224)
BATCH_SIZE  = 16

# Explicit order keeps indices aligned with DR severity 0-4
CLASS_ORDER = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]


def _make_generator(directory: Path, shuffle: bool, augment: bool = False, seed: int = 42):
    if augment:
        datagen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            rotation_range=15,
            width_shift_range=0.05,
            height_shift_range=0.05,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode="constant",
            cval=0,
        )
    else:
        datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    return datagen.flow_from_directory(
        str(directory),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASS_ORDER,
        shuffle=shuffle,
        seed=seed,
    )


def get_train_generator():
    return _make_generator(TRAIN_DIR, shuffle=True, augment=True)


def get_val_generator():
    return _make_generator(VAL_DIR, shuffle=False)


def get_test_generator():
    return _make_generator(TEST_DIR, shuffle=False)
