"""
Post-hoc probability calibration (Temperature Scaling) and reliability metrics.

Fits a single scalar temperature T > 0 per classifier on validation logits by
minimizing Negative Log-Likelihood (NLL) so sigmoid(logit / T) better reflects
empirical accuracy without modifying any trained model checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CALIBRATION_PATH = (
    PROJECT_ROOT / "result" / "objective_2" / "metrics" / "temperature_scaling.json"
)


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(x, dtype=np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-arr))


def apply_temperature_scaling(
    logits: np.ndarray | float,
    temperature: float = 1.0,
) -> np.ndarray:
    """Applies calibrated sigmoid(logit / T)."""
    t = max(float(temperature), 1e-4)
    return _sigmoid(np.asarray(logits, dtype=np.float64) / t)


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Computes binary cross-entropy (NLL) for a given temperature T."""
    probs = np.clip(apply_temperature_scaling(logits, temperature), 1e-7, 1.0 - 1e-7)
    y = np.asarray(labels, dtype=np.float64).ravel()
    return float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Computes mean squared probability error (Brier score)."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    return float(np.mean((p - y) ** 2))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) using equal-width bins."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    n = len(p)
    if n == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= bin_edges[i]) & (p <= bin_edges[i + 1])
        else:
            mask = (p >= bin_edges[i]) & (p < bin_edges[i + 1])
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(y[mask]))
        bin_conf = float(np.mean(p[mask]))
        ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    bounds: Tuple[float, float] = (0.05, 10.0),
) -> Dict[str, float]:
    """
    Fits scalar temperature T minimizing validation NLL and returns before/after
    calibration metrics (NLL, ECE, Brier score).
    """
    z = np.asarray(logits, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()

    probs_before = _sigmoid(z)
    nll_before = compute_nll(z, y, temperature=1.0)
    ece_before = compute_ece(probs_before, y)
    brier_before = compute_brier_score(probs_before, y)

    res = minimize_scalar(
        lambda t: compute_nll(z, y, temperature=float(t)),
        bounds=bounds,
        method="bounded",
    )
    best_t = float(res.x)

    probs_after = apply_temperature_scaling(z, best_t)
    nll_after = compute_nll(z, y, temperature=best_t)
    ece_after = compute_ece(probs_after, y)
    brier_after = compute_brier_score(probs_after, y)

    return {
        "temperature": round(best_t, 6),
        "n_samples": int(len(y)),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "brier_before": round(brier_before, 6),
        "brier_after": round(brier_after, 6),
    }


def load_temperatures(path: Optional[Path] = None) -> Dict[str, float]:
    """
    Loads per-model fitted temperatures from JSON.
    Returns an empty dict if calibration file does not yet exist (callers default to T=1.0).
    """
    target = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
    if not target.exists():
        return {}
    try:
        with target.open("r", encoding="utf-8") as f:
            data = json.load(f)
        out: Dict[str, float] = {}
        for k, v in data.items():
            if isinstance(v, dict) and "temperature" in v:
                out[k] = float(v["temperature"])
            elif isinstance(v, (int, float)):
                out[k] = float(v)
        return out
    except Exception:
        return {}
