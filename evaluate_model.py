"""
Driver Drowsiness Detection — Model Evaluation  v5
====================================================
SELF-CONTAINED. Works with either the fast CNN model (v5, default)
or the older dual-input CNN+LSTM model (v4) — auto-detected.

Usage:
    python evaluate_model.py --data_dir data --model models/drowsiness_model.h5

Your data folder must look like:
    data/
        open/    (eye-open images)
        closed/  (eye-closed images)
"""

import os, sys, argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, accuracy_score
)
import tensorflow as tf

# ─── Constants ────────────────────────────────────────────────────────────────
IMG_H, IMG_W = 64, 64
SEQ_LEN      = 10
BATCH_SIZE   = 64
SEED         = 42


# ─── Data helpers ─────────────────────────────────────────────────────────────
def load_images(data_dir: str):
    X, y = [], []
    for label, subdir in enumerate(["open", "closed"]):
        folder = os.path.join(data_dir, subdir)
        if not os.path.isdir(folder):
            sys.exit(f"\n[ERROR] Folder not found: {folder}\n"
                     f"        Make sure data/open/ and data/closed/ exist.")
        exts  = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
        files = sorted([f for f in os.listdir(folder) if f.lower().endswith(exts)])
        if not files:
            sys.exit(f"[ERROR] No images found in {folder}")
        print(f"  [{subdir:6s}]  {len(files):6d} images  →  label={label}")
        for fname in files:
            img = cv2.imread(os.path.join(folder, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_W, IMG_H)).astype("float32") / 255.0
            X.append(img[..., np.newaxis])
            y.append(float(label))
    return np.array(X, "float32"), np.array(y, "float32")


def make_sequences(X, y, seq_len):
    cnn_l, rnn_l, y_l = [], [], []
    for i in range(seq_len - 1, len(X)):
        cnn_l.append(X[i])
        rnn_l.append(X[i - seq_len + 1 : i + 1])
        y_l.append(y[i])
    return (np.array(cnn_l, "float32"),
            np.array(rnn_l, "float32"),
            np.array(y_l,   "float32"))


# ─── Evaluation ───────────────────────────────────────────────────────────────
def evaluate(args):
    np.random.seed(SEED)

    print("\n[1/3] Loading dataset …")
    X, y = load_images(args.data_dir)
    print(f"      Total {len(X)}  open={int((y==0).sum())}  closed={int((y==1).sum())}")

    if not os.path.exists(args.model):
        sys.exit(
            f"\n[ERROR] Model file not found: {args.model}\n"
            f"        Run train_model.py first."
        )
    print(f"\n[2/3] Loading model from {args.model} …")
    model = tf.keras.models.load_model(args.model)

    # Auto-detect single-input fast CNN (v5) vs dual-input CNN+LSTM (v4)
    dual_input = isinstance(model.input, dict) or (
        isinstance(model.input, list) and len(model.input) == 2
    )

    if dual_input:
        print("      Detected dual-input CNN+LSTM model.")
        print("[3/3] Building sequences …")
        Xc, Xr, ys = make_sequences(X, y, SEQ_LEN)
        print(f"      Sequences: {len(ys)}")
        print("\n── Running inference ────────────────────────────────")
        preds_prob = model.predict(
            {"cnn_input": Xc, "rnn_input": Xr},
            batch_size=BATCH_SIZE, verbose=1
        ).flatten()
        labels = ys.astype(int)
    else:
        print("      Detected fast single-input CNN model.")
        print("\n── Running inference ────────────────────────────────")
        preds_prob = model.predict(X, batch_size=BATCH_SIZE, verbose=1).flatten()
        labels = y.astype(int)

    preds = (preds_prob >= 0.5).astype(int)

    # ── Terminal report ───────────────────────────────────────────────────────
    print("\n── Classification Report ────────────────────────────────────")
    print(classification_report(labels, preds,
                                 target_names=["open (0)", "closed (1)"],
                                 digits=4))

    acc = accuracy_score(labels, preds)
    print(f"  Overall Accuracy : {acc*100:.2f}%")

    # ── Plots ─────────────────────────────────────────────────────────────────
    os.makedirs("plots", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Driver Drowsiness Model — Evaluation", fontsize=14, fontweight="bold")

    cm = confusion_matrix(labels, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=["Open", "Closed"],
                yticklabels=["Open", "Closed"],
                linewidths=0.5, linecolor="gray")
    axes[0].set_ylabel("Actual", fontsize=11)
    axes[0].set_title("Confusion Matrix", fontsize=12)

    tp = cm[1,1]; tn = cm[0,0]; fp = cm[0,1]; fn = cm[1,0]
    axes[0].set_xlabel(
        f"Predicted\n\nTP={tp}  TN={tn}  FP={fp}  FN={fn}", fontsize=10
    )

    fpr, tpr, thresholds = roc_curve(labels, preds_prob)
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, lw=2, color="#4C72B0",
                 label=f"AUC = {roc_auc:.4f}")
    axes[1].fill_between(fpr, tpr, alpha=0.1, color="#4C72B0")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")
    axes[1].set_xlabel("False Positive Rate", fontsize=11)
    axes[1].set_ylabel("True Positive Rate",  fontsize=11)
    axes[1].set_title("ROC Curve", fontsize=12)
    axes[1].legend(loc="lower right")
    axes[1].grid(True, alpha=0.3)

    open_probs   = preds_prob[labels == 0]
    closed_probs = preds_prob[labels == 1]
    axes[2].hist(open_probs,   bins=40, alpha=0.65, color="#2ecc71",
                 label="Open eyes",   density=True)
    axes[2].hist(closed_probs, bins=40, alpha=0.65, color="#e74c3c",
                 label="Closed eyes", density=True)
    axes[2].axvline(0.5, color="black", linestyle="--", lw=1.5,
                    label="Threshold = 0.50")
    axes[2].set_xlabel("Predicted Probability (Closed)", fontsize=11)
    axes[2].set_ylabel("Density", fontsize=11)
    axes[2].set_title("Prediction Distribution", fontsize=12)
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = "plots/evaluation.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

    print("\n── Summary ──────────────────────────────────────────────────")
    print(f"  Accuracy   : {acc*100:.2f}%")
    print(f"  ROC AUC    : {roc_auc:.4f}")
    print(f"  TP         : {tp}   (correctly flagged as drowsy)")
    print(f"  TN         : {tn}   (correctly flagged as alert)")
    print(f"  FP         : {fp}   (alert flagged as drowsy)")
    print(f"  FN         : {fn}   (drowsy missed — most dangerous)")
    print(f"\n  Evaluation plots saved → {out_path}")
    print("─────────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate trained drowsiness model")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--model",    default="models/drowsiness_model.h5")
    evaluate(p.parse_args())