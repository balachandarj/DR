"""
Train DenseNet201 on the organized DR dataset.
Saves best checkpoint to models/dr_model_best.keras and final model to models/dr_model_final.h5.
Run from project root: python3 src/train.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent))
from dataset import get_train_generator, get_val_generator
from model import build_model

MODELS_DIR   = Path("models")
OUTPUTS_DIR  = Path("outputs/plots")
EPOCHS       = 20
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def build_callbacks():
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "dr_model_best.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def plot_history(history, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history["accuracy"],     label="Train")
    ax1.plot(history.history["val_accuracy"], label="Val")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history.history["loss"],     label="Train")
    ax2.plot(history.history["val_loss"], label="Val")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("DenseNet201 — Training Curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Training curves saved → {out_path}")


if __name__ == "__main__":
    print("Loading data generators ...")
    train_gen = get_train_generator()
    val_gen   = get_val_generator()
    print(f"  Train batches: {len(train_gen)}  |  Val batches: {len(val_gen)}")
    print(f"  Class indices: {train_gen.class_indices}")

    print("\nBuilding model ...")
    model = build_model()
    model.summary(print_fn=lambda x: print(" ", x))

    print(f"\nTraining for up to {EPOCHS} epochs ...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=build_callbacks(),
    )

    final_path = MODELS_DIR / "dr_model_final.h5"
    model.save(str(final_path))
    print(f"\nFinal model saved → {final_path}")

    plot_history(history, OUTPUTS_DIR / "training_curves.png")

    best_val_acc = max(history.history["val_accuracy"])
    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print("Training complete. Run src/evaluate.py next.")
