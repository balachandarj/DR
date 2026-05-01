"""
Phase 2: Fine-tune the full DenseNet201 backbone on the DR dataset.
Loads the Phase 1 best checkpoint, unfreezes the backbone, and trains
with a 10x lower learning rate to avoid destroying pre-trained features.

Run from project root: python3 src/finetune.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent))
from dataset import get_train_generator, get_val_generator

MODELS_DIR   = Path("models")
OUTPUTS_DIR  = Path("outputs/plots")
PHASE1_MODEL = MODELS_DIR / "dr_model_best.h5"
BEST_FT      = MODELS_DIR / "dr_model_finetuned_best.h5"
FINAL_FT     = MODELS_DIR / "dr_model_finetuned_final.h5"
FINETUNE_LR  = 1e-5
EPOCHS       = 20

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def build_callbacks():
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_FT),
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
            min_lr=1e-8,
            verbose=1,
        ),
    ]


def plot_history(history, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history.history["accuracy"],     label="Train")
    ax1.plot(history.history["val_accuracy"], label="Val")
    ax1.set_title("Accuracy (fine-tune)")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(history.history["loss"],     label="Train")
    ax2.plot(history.history["val_loss"], label="Val")
    ax2.set_title("Loss (fine-tune)")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    fig.suptitle("DenseNet201 — Fine-Tuning Curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Fine-tune curves saved → {out_path}")


if __name__ == "__main__":
    if not PHASE1_MODEL.exists():
        print(f"ERROR: Phase 1 model not found at {PHASE1_MODEL}. Run src/train.py first.")
        sys.exit(1)

    print(f"Loading Phase 1 model: {PHASE1_MODEL}")
    model = tf.keras.models.load_model(str(PHASE1_MODEL))

    # Unfreeze the entire backbone
    model.layers[1].trainable = True
    total_trainable = sum(tf.size(v).numpy() for v in model.trainable_variables)
    print(f"Full backbone unfrozen. Trainable params: {total_trainable:,}")

    model.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=FINETUNE_LR),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc", multi_label=False),
        ],
    )

    print("\nLoading data generators ...")
    train_gen = get_train_generator()
    val_gen   = get_val_generator()
    print(f"  Train batches: {len(train_gen)}  |  Val batches: {len(val_gen)}")

    print(f"\nFine-tuning for up to {EPOCHS} epochs at lr={FINETUNE_LR} ...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=build_callbacks(),
    )

    model.save(str(FINAL_FT))
    print(f"\nFinal fine-tuned model saved → {FINAL_FT}")

    plot_history(history, OUTPUTS_DIR / "finetune_curves.png")

    best_val_acc = max(history.history["val_accuracy"])
    print(f"\nBest fine-tune val accuracy: {best_val_acc:.4f}")
    print("Fine-tuning complete. Run src/evaluate.py --model finetuned to evaluate.")
