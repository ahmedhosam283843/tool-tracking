"""Quantitative evaluation of attribution methods.

Five properties, each reported so that **higher is better**:

=================  =====================================================================
Faithfulness       Quantus FaithfulnessCorrelation: do features with high attribution
                   change the prediction most when removed (replaced by the mean)?
Robustness         -1 x Quantus MaxSensitivity: how little the explanation changes under
                   small input noise.
Randomisation      1 - mean |Spearman rho| between explanations of the trained model and of
                   a model with re-initialised weights (Adebayo et al. sanity check). An
                   explanation that ignores the weights scores 0.
Stability          -1 x mean pairwise DTW distance between the temporal attribution profiles
                   of windows of the same predicted class (profiles L1-normalised, so
                   methods with different attribution scales are comparable).
Contrastivity      1 - mean cosine similarity between the explanation for the predicted
                   class and for the least likely class; class-specific explanations score high.
=================  =====================================================================
"""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pandas as pd
import quantus
import torch
import torch.nn as nn
from fastdtw import fastdtw
from scipy.stats import spearmanr

from .explain import METHODS, attribute, explain_numpy

METRICS = ["Faithfulness", "Robustness", "Randomisation", "Stability", "Contrastivity"]


def randomised_copy(model: nn.Module, seed: int = 0) -> nn.Module:
    """Copy of ``model`` with every Conv1d / Linear layer re-initialised."""
    torch.manual_seed(seed)
    rand = copy.deepcopy(model).eval()
    for m in rand.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            m.reset_parameters()
    return rand


def randomisation_score(model, method, x, y, attrs) -> float:
    rand_attrs = attribute(randomised_copy(model), method, x, y).detach().cpu().numpy()
    rhos = []
    for a, r in zip(attrs, rand_attrs):
        a, r = np.abs(a).ravel(), np.abs(r).ravel()
        rhos.append(0.0 if a.std() == 0 or r.std() == 0 else abs(spearmanr(a, r)[0]))
    return 1.0 - float(np.mean(rhos))


def stability_score(attrs, y) -> float:
    profiles = np.abs(attrs).mean(axis=1)  # (N, L): importance over time
    profiles = profiles / (profiles.sum(axis=1, keepdims=True) + 1e-12)
    dists = []
    for c in np.unique(y):
        p = profiles[y == c]
        dists += [fastdtw(p[i], p[j], dist=lambda a, b: abs(a - b))[0]
                  for i in range(len(p)) for j in range(i + 1, len(p))]
    return -float(np.mean(dists)) if dists else np.nan


def contrastivity_score(model, method, x, attrs) -> float:
    with torch.no_grad():
        least_likely = model(x).argmin(dim=1)
    other = attribute(model, method, x, least_likely).detach().cpu().numpy()
    a, b = attrs.reshape(len(attrs), -1), other.reshape(len(other), -1)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return 1.0 - float(np.mean(cos))


def quantus_metrics(n_features: int):
    return {
        "Faithfulness": quantus.FaithfulnessCorrelation(
            nr_runs=50, subset_size=max(1, n_features // 10), perturb_baseline="mean",
            perturb_func=quantus.perturb_func.baseline_replacement_by_indices,
            similarity_func=quantus.similarity_func.correlation_pearson,
            abs=True, return_aggregate=False, disable_warnings=True),
        "Robustness": quantus.MaxSensitivity(
            nr_samples=10, lower_bound=0.2, perturb_func=quantus.perturb_func.uniform_noise,
            norm_numerator=quantus.norm_func.fro_norm, norm_denominator=quantus.norm_func.fro_norm,
            disable_warnings=True),
    }


def evaluate_explanations(model: nn.Module, x: torch.Tensor, methods=METHODS, seed: int = 72) -> pd.DataFrame:
    """Score every method on the batch ``x`` (B, C, L), explaining the model's own predictions."""
    device = next(model.parameters()).device
    model.eval()
    x = x.to(device)
    with torch.no_grad():
        y_pred = model(x).argmax(dim=1)
    x_np, y_np = x.detach().cpu().numpy(), y_pred.cpu().numpy()
    q_metrics = quantus_metrics(x_np[0].size)

    rows = []
    for method in methods:
        torch.manual_seed(seed)
        np.random.seed(seed)
        attrs = attribute(model, method, x, y_pred).detach().cpu().numpy()
        row = {"Method": method}
        for name, metric in q_metrics.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = metric(model=model, x_batch=x_np, y_batch=y_np, a_batch=attrs, device=str(device),
                                explain_func=explain_numpy, explain_func_kwargs={"method": method})
            value = float(np.nanmean(scores))
            row[name] = -value if name == "Robustness" else value
        row["Randomisation"] = randomisation_score(model, method, x, y_pred, attrs)
        row["Stability"] = stability_score(attrs, y_np)
        row["Contrastivity"] = contrastivity_score(model, method, x, attrs)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Method")[METRICS]


def balanced_indices(y: np.ndarray, per_class: int = 8, seed: int = 72) -> np.ndarray:
    """Up to ``per_class`` random indices per class, so rare classes are represented in the XAI batch."""
    rng = np.random.default_rng(seed)
    picks = [rng.choice(np.flatnonzero(y == c), size=min(per_class, (y == c).sum()), replace=False)
             for c in np.unique(y)]
    return np.sort(np.concatenate(picks))


def normalise_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Min-max scale each metric column to [0, 1] (1 = best method on that metric)."""
    return (df - df.min()) / (df.max() - df.min()).replace(0, 1)
