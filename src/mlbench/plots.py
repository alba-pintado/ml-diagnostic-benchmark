"""Figures in a soft pink palette (print-friendly, no dark backgrounds)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

PINK, DEEP, ROSE, MAUVE, GREY = "#E25A8B", "#7A2048", "#F4A3BE", "#A86B8C", "#B9A9B1"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#C9B4BE", "axes.labelcolor": DEEP,
                     "xtick.color": "#6b4b5a", "ytick.color": "#6b4b5a", "axes.titleweight": "bold",
                     "axes.titlecolor": DEEP, "axes.spines.top": False, "axes.spines.right": False})


def plot_all(cv, agg, y_te, final, best, out: Path):
    order = list(agg.index)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    data = [cv.loc[cv.model == m, "mcc"] for m in order]
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.55, medianprops={"color": DEEP, "lw": 2}, whiskerprops={"color": MAUVE}, capprops={"color": MAUVE}, flierprops={"markeredgecolor": MAUVE})
    for patch, m in zip(bp["boxes"], order):
        patch.set(facecolor=PINK if m == best else (GREY if m.startswith("Dummy") else ROSE), edgecolor=DEEP, alpha=.9)
    ax.set_yticks(range(1, len(order) + 1), order); ax.set_xlabel("MCC (outer folds, 5×2 repeated)")
    ax.set_title("Nested cross-validation on the training set"); ax.axvline(0, color=GREY, ls="--", lw=1)
    fig.tight_layout(); fig.savefig(out / "nested_cv_mcc.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    for (name, f), col in zip(final.items(), [PINK, MAUVE]):
        fpr, tpr, _ = roc_curve(y_te, f["scores"]); ax.plot(fpr, tpr, color=col, lw=2.4, label=name)
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1, label="chance")
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", title="ROC on the locked test set"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "test_roc.png", dpi=160); plt.close(fig)

    from .metrics import confusion
    c = confusion(y_te, final[best]["pred"]); m = np.array([[c["tp"], c["fp"]], [c["fn"], c["tn"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("p", ["#FFF5F9", PINK]))
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{['TP','FP','FN','TN'][i*2+j]}\n{v}", ha="center", va="center", color=DEEP, fontsize=13, weight="bold")
    ax.set_xticks([0, 1], ["Malignant", "Benign"]); ax.set_yticks([0, 1], ["Pred. malignant", "Pred. benign"])
    ax.set_xlabel("Actual"); ax.set_title(f"{best} · test set")
    fig.tight_layout(); fig.savefig(out / "test_confusion.png", dpi=160); plt.close(fig)
