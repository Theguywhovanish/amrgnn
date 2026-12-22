
import numpy as np
import matplotlib.pyplot as plt

# Antibiotics
antibiotics = [
    "Ceftriaxone",
    "Ciprofloxacin",
    "Gentamicin",
    "Meropenem",
    "Tetracycline",
    "Tobramycin"
]

# GNN: 10-split evaluation (mean ± SD)
gnn_auroc = [0.943, 0.938, 0.814, 0.890, 0.883, 0.771]
gnn_auroc_sd = [0.022, 0.022, 0.031, 0.040, 0.038, 0.054]

gnn_bal_acc = [0.843, 0.839, 0.713, 0.819, 0.798, 0.700]

gnn_f1 = [0.957, 0.921, 0.832, 0.725, 0.902, 0.765]
gnn_f1_sd = [0.014, 0.016, 0.028, 0.042, 0.029, 0.070]

# Baseline
baseline_auroc = [0.918, 0.958, 0.743, 0.833, 0.911, 0.765]
baseline_bal_acc = [0.754, 0.844, 0.644, 0.770, 0.783, 0.666]
baseline_f1 = [0.957, 0.879, 0.723, 0.660, 0.913, 0.700]

# Plotting function
def plot_comparison(gnn, baseline, title, filename,
                    gnn_sd=None):
    x = np.arange(len(antibiotics))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        x - width / 2,
        gnn,
        width,
        label="GNN (10-split evaluation)",
        yerr=gnn_sd,
        capsize=4
    )

    ax.bar(
        x + width / 2,
        baseline,
        width,
        label="Baseline"
    )

    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12)
    ax.set_xlabel("Antibiotic", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(antibiotics, rotation=25, ha="right")
    ax.set_ylim(0.5, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    fig.savefig(f"{filename}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{filename}.pdf", bbox_inches="tight")
    plt.show()


# Graph 1: AUROC
plot_comparison(
    gnn_auroc,
    baseline_auroc,
    "AUROC Comparison",
    "auroc_comparison",
    gnn_sd=gnn_auroc_sd
)

# Graph 2: Balanced Accuracy
plot_comparison(
    gnn_bal_acc,
    baseline_bal_acc,
    "Balanced Accuracy Comparison",
    "balanced_accuracy_comparison"
)

# Graph 3: Resistant F1
plot_comparison(
    gnn_f1,
    baseline_f1,
    "Resistant F1 Comparison",
    "resistant_f1_comparison",
    gnn_sd=gnn_f1_sd
)