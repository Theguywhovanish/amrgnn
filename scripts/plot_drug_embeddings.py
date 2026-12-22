"""Stage 1 drug-embedding sanity check: PCA, t-SNE, and antibiotic-class clustering."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.amr_drug_film import ANTIBIOTIC_CLASSES  # noqa: E402


CLASS_COLORS = {
    "Beta-lactam": "#1f77b4",
    "Aminoglycoside": "#d62728",
    "Fluoroquinolone": "#2ca02c",
    "Tetracycline": "#9467bd",
    "Nitrofuran": "#ff7f0e",
    "Folate-pathway": "#8c564b",
    "Other": "#7f7f7f",
}


def clustering_metrics(embeddings: np.ndarray, drugs: Sequence[str]) -> dict:
    """Compute within-class vs between-class cosine similarity and silhouette score."""
    classes = [ANTIBIOTIC_CLASSES.get(d, "Other") for d in drugs]
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = embeddings / np.clip(norms, 1e-12, None)
    cos = unit @ unit.T

    within, between = [], []
    for i in range(len(drugs)):
        for j in range(i + 1, len(drugs)):
            if classes[i] == classes[j]:
                within.append(float(cos[i, j]))
            else:
                between.append(float(cos[i, j]))

    counts = {c: classes.count(c) for c in set(classes)}
    multi_idx = [i for i, c in enumerate(classes) if counts[c] >= 2]
    sil = None
    if len(multi_idx) >= 4 and len({classes[i] for i in multi_idx}) >= 2:
        sil = float(
            silhouette_score(
                unit[multi_idx],
                [classes[i] for i in multi_idx],
                metric="cosine",
            )
        )
    mean_within = float(np.mean(within)) if within else None
    mean_between = float(np.mean(between)) if between else None
    gap = (
        None
        if (mean_within is None or mean_between is None)
        else float(mean_within - mean_between)
    )
    return {
        "within_class_cosine": mean_within,
        "between_class_cosine": mean_between,
        "cosine_gap": gap,
        "multi_class_silhouette_cosine": sil,
    }


def project_2d(embeddings: np.ndarray, seed: int = 422) -> tuple[np.ndarray, np.ndarray]:
    """Return (pca_2d, tsne_2d) coordinates for [n_drugs, D] embeddings."""
    pca_2d = PCA(n_components=2, random_state=seed).fit_transform(embeddings)
    perplexity = max(2, min(5, len(embeddings) - 1))
    tsne_2d = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(embeddings)
    return pca_2d, tsne_2d


def save_drug_embedding_diagnostic(
    structure_emb: np.ndarray,
    combined_emb: np.ndarray,
    drugs: Sequence[str],
    out_dir: str | Path,
    prefix: str = "stage1_drug_embeddings",
    seed: int = 422,
) -> dict:
    """Plot PCA and t-SNE of Stage 1 drug embeddings and save clustering metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    classes = [ANTIBIOTIC_CLASSES.get(d, "Other") for d in drugs]

    struct_metrics = clustering_metrics(structure_emb, drugs)
    comb_metrics = clustering_metrics(combined_emb, drugs)

    struct_pca, struct_tsne = project_2d(structure_emb, seed=seed)
    comb_pca, comb_tsne = project_2d(combined_emb, seed=seed)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)
    panels = [
        (axes[0, 0], struct_pca, f"Structure-only PCA (gap={struct_metrics['cosine_gap']:.3f})"),
        (axes[0, 1], struct_tsne, f"Structure-only t-SNE (sil={struct_metrics['multi_class_silhouette_cosine']:.3f})"
         if struct_metrics["multi_class_silhouette_cosine"] is not None else "Structure-only t-SNE"),
        (axes[1, 0], comb_pca, f"Structure + ID PCA (gap={comb_metrics['cosine_gap']:.3f})"),
        (axes[1, 1], comb_tsne, f"Structure + ID t-SNE (sil={comb_metrics['multi_class_silhouette_cosine']:.3f})"
         if comb_metrics["multi_class_silhouette_cosine"] is not None else "Structure + ID t-SNE"),
    ]
    for ax, coords, title in panels:
        for cls_name in sorted(set(classes), key=lambda c: list(CLASS_COLORS).index(c) if c in CLASS_COLORS else 99):
            idx = [i for i, c in enumerate(classes) if c == cls_name]
            ax.scatter(
                coords[idx, 0],
                coords[idx, 1],
                c=CLASS_COLORS.get(cls_name, "#7f7f7f"),
                label=cls_name,
                s=65,
                alpha=0.9,
                edgecolors="white",
                linewidths=0.6,
            )
        for i, drug in enumerate(drugs):
            ax.annotate(drug, (coords[i, 0], coords[i, 1]), fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(6, len(labels)), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    plot_file = out_path / f"{prefix}.png"
    fig.savefig(plot_file, dpi=150)
    plt.close(fig)

    gap = struct_metrics["cosine_gap"]
    sil = struct_metrics["multi_class_silhouette_cosine"]
    clustered = (gap is not None and gap > 0.05) and (sil is None or sil > 0.0)
    verdict = (
        "Structure embeddings cluster by antibiotic class."
        if clustered
        else "Weak class clustering in structure embeddings; consider raising --id-dropout or trying --drug-encoder fingerprint."
    )
    report = {
        "drugs": list(drugs),
        "classes": classes,
        "structure_only": struct_metrics,
        "structure_plus_id": comb_metrics,
        "verdict": verdict,
        "plot": str(plot_file),
    }
    (out_path / f"{prefix}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
