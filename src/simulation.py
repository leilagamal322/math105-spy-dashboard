"""Monte Carlo simulation of one year (252 trading days) of investing $10,000.

Normal model:   simulated return = mean + std x Z,  Z ~ N(0, 1)
Bootstrap model: each simulated day is a randomly chosen real historical day.
Parameters come from the TRAINING period (2015-2022) so the simulation can be
compared with what actually happened in 2023 (first year of the test period).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_SIMS = 1_000
N_DAYS = 252
SEED = 105


def simulate_normal(mean_pct: float, std_pct: float, initial: float = 10_000,
                    n_sims: int = N_SIMS, n_days: int = N_DAYS, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_sims, n_days))
    daily = (mean_pct + std_pct * z) / 100
    return initial * np.cumprod(1 + daily, axis=1)      # shape (sims, days)


def simulate_bootstrap(hist_returns_pct: np.ndarray, initial: float = 10_000,
                       n_sims: int = N_SIMS, n_days: int = N_DAYS, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed + 1)
    daily = rng.choice(np.asarray(hist_returns_pct) / 100, size=(n_sims, n_days), replace=True)
    return initial * np.cumprod(1 + daily, axis=1)


def summarize_paths(paths: np.ndarray, initial: float = 10_000) -> dict:
    final = paths[:, -1]
    return {
        "simulations": int(paths.shape[0]), "days": int(paths.shape[1]),
        "average_final_$": float(final.mean()),
        "median_final_$": float(np.median(final)),
        "prob_losing_money": float((final < initial).mean()),
        "prob_gain_at_least_10pct": float((final >= 1.10 * initial).mean()),
        "best_$": float(final.max()), "worst_$": float(final.min()),
        "p5_$": float(np.percentile(final, 5)), "p95_$": float(np.percentile(final, 95)),
        "std_final_$": float(final.std(ddof=1)),
    }
