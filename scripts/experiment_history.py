"""Local, aggregate-only training histories. No test data or model calls.

Plot a completed or partial CSV with python scripts/experiment_history.py FILE.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

if __package__:
    from .model_names import model_name
else:
    from model_names import model_name


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _slug(text):
    return re.sub(r"[^a-zA-Z0-9_+.-]+", "_", str(text)).strip("._") or "all"


class History:
    """Write one CSV per fit, including early-stopping epochs after the best one."""

    fields = ("model", "model_id", "task", "target", "stage", "epoch", "updates", "train_loss",
              "val_loss", "val_log_loss", "val_auroc", "val_ap", "val_brier",
              "val_macro_auroc", "train_n", "val_n", "best_epoch_so_far", "stopping_epoch",
              "epoch_seconds", "lr")

    def __init__(self, out, model, task, target="all", stage="fit", *, encoder="gine",
                 layout="legacy"):
        label = model_name(model, Path(out).name, stage=stage, encoder=encoder)
        self.info = dict(model=label, model_id=model, task=task, target=target, stage=stage)
        root = Path(out) / "history"
        if layout == "standard":
            stage_file = f"{_slug(stage)}_history.csv"
            self.path = root / f"fold_{task:02d}" / _slug(target) / stage_file
        elif layout == "legacy":
            self.path = (root / _slug(model) /
                         f"task_{task:02d}__{_slug(target)}__{_slug(stage)}.csv")
        else:
            raise ValueError(f"Unknown history layout: {layout}")
        self.last_epoch = 0
        self.updates = 0
        self.stopping_epoch = None

    def record(self, epoch, train_loss, *, updates=1, y=None, probability=None,
               val_loss=None, macro_auroc=None, best_epoch=None,
               train_n=None, epoch_seconds=None, lr=None, stopping_epoch=None):
        if epoch != self.last_epoch + 1:
            raise ValueError("History epochs must start at 1 and be contiguous")
        if (y is None) != (probability is None):
            raise ValueError("Validation labels and probabilities must be supplied together")
        row = dict(self.info, epoch=epoch, updates=self.updates + updates,
                   train_loss=float(_array(train_loss).item()), val_loss=val_loss,
                   val_macro_auroc=macro_auroc, train_n=train_n,
                   best_epoch_so_far=best_epoch, stopping_epoch=stopping_epoch,
                   epoch_seconds=epoch_seconds, lr=lr)
        if y is not None:
            y, p = _array(y), _array(probability)
            if (not len(y) or len(y) != len(p) or not np.isin(y, [0, 1]).all()
                    or not ((p >= 0) & (p <= 1)).all()):
                raise ValueError("Invalid validation observations for history")
            q = np.clip(p, 1e-15, 1 - 1e-15)
            row.update(val_n=len(y), val_brier=float(np.mean((p - y) ** 2)),
                       val_log_loss=float(-np.mean(y * np.log(q) + (1-y) * np.log1p(-q))))
            if y.min() != y.max():
                row.update(val_auroc=float(roc_auc_score(y, p)),
                           val_ap=float(average_precision_score(y, p)))
        if not self.last_epoch:
            self.path.parent.mkdir(exist_ok=True, parents=True)
            original = self.path
            attempt = 1
            while True:
                try:
                    with self.path.open("x", newline="", encoding="utf-8") as f:
                        csv.DictWriter(f, self.fields).writeheader()
                    break
                except FileExistsError:
                    attempt += 1
                    self.path = original.with_name(f"{original.stem}__{attempt}.csv")
        with self.path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, self.fields).writerow(row)
        self.updates = row["updates"]
        self.last_epoch = epoch

    def finish(self, stopping_epoch=None):
        """Stamp the actual stopping epoch onto every recorded row without altering metrics."""
        if not self.last_epoch:
            return
        stop = self.last_epoch if stopping_epoch is None else int(stopping_epoch)
        self.stopping_epoch = stop
        with self.path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row["stopping_epoch"] = stop
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, self.fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(self.path)


def plot_history(source, destination=None):
    """Also accepts Lightning CSVLogger's separate rows for a single epoch."""
    import pandas as pd
    from matplotlib.figure import Figure

    source = Path(source)
    frame = pd.read_csv(source).dropna(subset=["epoch"]).groupby("epoch").last()
    if frame.empty or "train_loss" not in frame:
        raise ValueError(f"No epoch training losses in {source}")
    panels = [
        ("Loss", {"train_loss": "Training", "val_loss": "Validation",
                  "val_log_loss": "Validation (unweighted)"}),
        ("Score", {"train_auroc": "Train AUROC", "val_auroc": "Validation AUROC",
                   "val_macro_auroc": "Validation macro AUROC", "val_ap": "Validation AP",
                   "val_brier": "Validation Brier"}),
    ]
    visible = [(title, [(key, label) for key, label in keys.items()
                        if key in frame and frame[key].notna().any()]) for title, keys in panels]
    visible = [(title, lines) for title, lines in visible if lines]
    fig = Figure(figsize=(9, 3.3 * len(visible)), layout="constrained")
    axes = fig.subplots(len(visible), 1, squeeze=False, sharex=True)[:, 0]
    for ax, (title, lines) in zip(axes, visible):
        for key, label in lines:
            ax.plot(frame.index, frame[key], label=label, marker="." if len(frame) < 20 else None)
        if "best_epoch_so_far" in frame and frame.best_epoch_so_far.notna().any():
            best = int(frame.best_epoch_so_far.dropna().iloc[-1])
            ax.axvline(best, color="0.35", linestyle="--", label=f"Selected epoch {best}")
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, ncol=2)
    axes[-1].set_xlabel("Epoch")
    if "model" in frame and frame.model.notna().any():
        from textwrap import fill
        label = frame.model.dropna().iloc[0]
        if "model_id" not in frame:
            label = model_name(label, source.parents[2].name if len(source.parents) > 2 else "")
        detail = source.stem.replace("__", " · ")
        if {"task", "target", "stage"}.issubset(frame.columns):
            last = frame.iloc[-1]
            detail = f"Task {last.task} · {last.target} · {last.stage}"
        title = fill(label, width=70) + "\n" + detail
    else:
        title = f"{source.parent.name} / {source.stem}"
    fig.suptitle(title)
    path = Path(destination) if destination else source.with_suffix(".png")
    fig.savefig(path, dpi=150)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    for source in parser.parse_args().csv:
        paths = sorted(source.rglob("*.csv")) if source.is_dir() else [source]
        if not paths:
            parser.error(f"No history files in {source}")
        for path in paths:
            print(plot_history(path))
