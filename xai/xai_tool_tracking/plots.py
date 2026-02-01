"""Figures used in the notebook and README."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import LineCollection
from sklearn.metrics import confusion_matrix

FIGURE_DIR = Path("figures")

METHOD_COLORS = {
    "Gradient": "#7f7f7f",
    "Integrated Gradients": "#d62728",
    "SmoothGrad": "#1f77b4",
    "Guided Backprop": "#ff7f0e",
    "LIME": "#9467bd",
    "Kernel SHAP": "#8c564b",
    "Grad-CAM": "#2ca02c",
}


def save(fig, name: str, directory: Path = FIGURE_DIR) -> Path:
    """Save ``fig`` as PNG (renders on GitHub). Call before ``plt.show()``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_window_example(recording, channel_names, label_id: int = 2, label_name: str = "tightening",
                        window_length: float = 0.2, span: int = 300):
    """Synchronised ACC and GYR signals around the first ``label_id`` segment, with one input window
    highlighted and the labelled activity shaded."""
    onset = int(np.argmax(recording.labels == label_id))
    start = max(0, onset - span // 3)
    sl = slice(start, start + span)
    t = recording.data[sl, 0] - recording.data[start, 0]
    active = recording.labels[sl] == label_id
    w0 = t[span // 3 + 15]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    for ax, (offset, unit) in zip(axes, [(0, "Accel. (m/s²)"), (3, "Gyro. (rad/s)")]):
        for c in range(3):
            ax.plot(t, recording.data[sl, 1 + offset + c], lw=1.4, label=channel_names[offset + c])
        ax.fill_between(t, 0, 1, where=active, transform=ax.get_xaxis_transform(), color="0.85", label=label_name)
        ax.axvspan(w0, w0 + window_length, color="tab:green", alpha=0.25, label=f"{window_length:g} s window")
        ax.set_ylabel(unit)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize="small", frameon=False)
        ax.grid(alpha=0.3)
    axes[1].set_xlabel("Time (s)")
    fig.suptitle("Synchronised IMU signals and windowing", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_results_bar(results: pd.DataFrame, metric: str = "Macro-F1"):
    df = results.sort_values(metric)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(df.index, df[metric], color="#4c72b0")
    for y, v in enumerate(df[metric]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"Test {metric}")
    ax.set_title(f"Model comparison ({metric})", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_confusion(y_true, y_pred, class_names, title: str, exclude=None, normalize: bool = True):
    """Confusion matrix (row-normalised by default); windows whose true class is in ``exclude`` are dropped."""
    keep = [i for i, n in enumerate(class_names) if n not in (exclude or [])]
    mask = np.isin(y_true, keep)
    cm = confusion_matrix(y_true[mask], y_pred[mask], labels=keep)
    data = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(data, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=[class_names[i] for i in keep], yticklabels=[class_names[i] for i in keep])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    fig.tight_layout()
    return fig


def plot_metric_heatmap(scores: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.heatmap(scores, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, ax=ax,
                cbar_kws={"label": "normalised score (1 = best)"})
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    return fig


def plot_radar(normalised: dict[str, pd.DataFrame], top_k: int = 4):
    """One radar per model with its ``top_k`` methods (by mean normalised score)."""
    metrics = list(next(iter(normalised.values())).columns)
    theta = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    fig, axes = plt.subplots(1, len(normalised), figsize=(6.5 * len(normalised), 7), subplot_kw={"polar": True})
    for ax, (model, df) in zip(np.atleast_1d(axes), normalised.items()):
        top = df.loc[df.mean(axis=1).sort_values(ascending=False).index[:top_k]]
        for method, row in top.iterrows():
            values = np.r_[row.values, row.values[:1]]
            angles = np.r_[theta, theta[:1]]
            ax.plot(angles, values, lw=2.2, color=METHOD_COLORS.get(method), label=method)
            ax.fill(angles, values, color=METHOD_COLORS.get(method), alpha=0.08)
        ax.set_theta_zero_location("N")
        ax.set_xticks(theta)
        ax.set_xticklabels(metrics, fontsize=11)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels([])
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", pad=14)
        ax.set_title(model, fontweight="bold", fontsize=14, pad=48)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=10, frameon=False)
    fig.suptitle(f"Top {top_k} attribution methods per model (normalised scores, outer = better)",
                 fontweight="bold", fontsize=13, y=1.03)
    fig.tight_layout()
    return fig


def plot_attribution_map(attr: np.ndarray, channel_names, title: str):
    """Heatmap of a single window's attribution (channels x time)."""
    vmax = np.percentile(np.abs(attr), 99) or 1.0
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(channel_names) + 1.8))
    sns.heatmap(attr, ax=ax, cmap="coolwarm", center=0, vmin=-vmax, vmax=vmax, yticklabels=channel_names,
                cbar_kws={"label": "attribution"})
    ax.set_xlabel("Time step")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_top_channels(x: np.ndarray, attr: np.ndarray, channel_names, title: str, k: int = 3):
    """The ``k`` channels with the largest total |attribution|, coloured by attribution over time."""
    order = np.argsort(np.abs(attr).sum(axis=1))[::-1][:k]
    vmax = np.abs(attr[order]).max() or 1.0
    norm = plt.Normalize(-vmax, vmax)
    t = np.arange(x.shape[1])
    fig, axes = plt.subplots(k, 1, figsize=(10, 2.2 * k), sharex=True)
    for ax, c in zip(np.atleast_1d(axes), order):
        pts = np.array([t, x[c]]).T.reshape(-1, 1, 2)
        lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap="coolwarm", norm=norm, lw=2.5)
        lc.set_array(attr[c, :-1])
        ax.add_collection(lc)
        ax.autoscale_view()
        ax.axhline(0, color="black", lw=0.5, alpha=0.3)
        ax.set_ylabel(channel_names[c], rotation=0, labelpad=30)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[-1].set_xlabel("Time step")
    fig.colorbar(lc, ax=axes, label="attribution (red = supports the class)", fraction=0.025, pad=0.02)
    fig.suptitle(title, fontweight="bold")
    return fig
