"""
Evaluate the best saved model on the held-out test set.
Outputs classification report + confusion matrix heatmap.
Run from project root:
  python3 src/evaluate.py                     # Phase 1 model
  python3 src/evaluate.py --model finetuned   # Fine-tuned model
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).parent))
from dataset import get_test_generator

_finetuned = "--model" in sys.argv and "finetuned" in sys.argv
MODEL_PATH   = Path("models/dr_model_finetuned_best.h5" if _finetuned else "models/dr_model_best.h5")
REPORTS_DIR  = Path("outputs/reports")
PLOTS_DIR    = Path("outputs/plots")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_DISPLAY = [
    "No DR",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "Proliferative DR",
]


def plot_confusion_matrix(cm: np.ndarray, out_path: Path):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, data, fmt, title in [
        (axes[0], cm,      "d",    "Counts"),
        (axes[1], cm_norm, ".2f",  "Row-normalized"),
    ]:
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=CLASS_DISPLAY, yticklabels=CLASS_DISPLAY,
            ax=ax, linewidths=0.5,
        )
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.suptitle("DenseNet201 — Confusion Matrix (Test Set)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved → {out_path}")


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        print(f"ERROR: Model not found at {MODEL_PATH}. Run src/train.py first.")
        sys.exit(1)

    print(f"Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)

    print("Running inference on test set ...")
    test_gen = get_test_generator()
    y_pred_proba = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = test_gen.classes

    report = classification_report(y_true, y_pred, target_names=CLASS_DISPLAY, digits=4)
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT — TEST SET")
    print("=" * 60)
    print(report)

    report_path = REPORTS_DIR / "classification_report.txt"
    report_path.write_text(report)
    print(f"Report saved → {report_path}")

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, PLOTS_DIR / "confusion_matrix.png")

    overall_acc = np.mean(y_pred == y_true)
    print(f"\nOverall test accuracy: {overall_acc:.4f}")
