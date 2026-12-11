"""Covariate-adjusted LoC: a regression of raw proportions, tested by Freedman–Lane permutation.

Model, one regression per covariable level k, samples s = 1 … N:

    log(μ_sk + ε) = X_s β_k,        variance function V(μ) = μ + ε,        weights w_s

fitted by quasi-likelihood. With this link and variance the estimating equations are

    Σ_s w_s x_s (p_sk − μ_sk) = 0,        p_sk = c_sk / n_s

linear in the raw proportions, so they are unbiased whatever the number of cells per sample
(E[c/n] = π), the property behind LoC's calibration. w_s and ε are LoC's (√n capped at twice the
median; a quarter of a cell at the median sample size). With X = [1, group] the fit is exactly
LoC's two-group statistic, β_group = log(m_A + ε) − log(m_B + ε).

Test of the group, adjusted for covariates Z (intercept + covariates), per level k:
  1. fit the reduced model (Z only): fitted μ0, residuals r = p − μ0;
  2. residualise the group indicator on Z with the information weights w (μ0 + ε): x̃;
  3. studentised score S = Σ w x̃ r / √(Σ w² x̃² r²), robust to unequal residual variances
     (e.g. samples of different depth);
  4. null: Freedman–Lane, the residuals shuffled among samples (r*_s = r_π(s)), each sample
     keeping its own fitted value, weight and x̃; S recomputed for every shuffle, the same
     shuffles for every level.
The score form needs no refit per shuffle. Prototype and benchmark:
simulation_benchmark/covariate/ (loc_regression.py, age_null.py).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def covariate_matrix(metadata: pd.DataFrame, sample_col: str, sample_order: Sequence[str],
                     covariates: Sequence[str]):
    """Per-sample design of the covariates: an intercept, numeric covariates standardised,
    categorical ones as indicator columns (first level dropped).

    Returns ``(Z, names)`` with ``Z`` of shape ``(n_samples, 1 + n_columns)``, rows in
    ``sample_order``. Raises ValueError for a covariate that varies within a sample, has
    missing values, or is constant.
    """
    per_sample = metadata.groupby(metadata[sample_col].astype(str), observed=True)
    cols, names = [np.ones(len(sample_order))], ["(intercept)"]
    for cov in covariates:
        values = metadata[cov]
        if values.isna().any():
            raise ValueError(f"Covariate {cov!r} has missing values.")
        varying = per_sample[cov].nunique()
        varying = varying[varying > 1].index.tolist()
        if varying:
            raise ValueError(f"Covariate {cov!r} must be constant within each sample; it varies in "
                             f"{varying[:5]}.")
        v = per_sample[cov].first().reindex(list(sample_order))
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            x = v.to_numpy(dtype=float)
            sd = x.std()
            if not np.isfinite(sd) or sd == 0:
                raise ValueError(f"Covariate {cov!r} is constant across the samples.")
            cols.append((x - x.mean()) / sd)
            names.append(cov)
        else:
            levels = sorted(pd.unique(v.astype(str)))
            if len(levels) < 2:
                raise ValueError(f"Covariate {cov!r} has a single level across the samples.")
            for level in levels[1:]:
                cols.append((v.astype(str) == level).to_numpy(dtype=float))
                names.append(f"{cov}[{level}]")
    return np.column_stack(cols), names


def fit_log_eps(P: np.ndarray, X: np.ndarray, w: np.ndarray, eps: float,
                max_iter: int = 100, tol: float = 1e-10, beta0: np.ndarray | None = None):
    """Fit ``log(μ + ε) = X β`` with ``V(μ) = μ + ε`` and weights ``w`` for every column of P.

    ``P`` (N, K) raw proportions; ``X`` (N, q) with the intercept first. Fisher scoring
    (= Newton here), started from ``beta0`` if given. Returns ``beta`` (K, q) and ``mu`` (N, K).
    """
    K = P.shape[1]
    if beta0 is not None:
        beta = np.array(beta0, dtype=float)
    else:
        beta = np.zeros((K, X.shape[1]))
        beta[:, 0] = np.log(w @ P / w.sum() + eps)
    for _ in range(max_iter):
        d = np.exp(X @ beta.T)                           # μ + ε, (N, K)
        score = X.T @ (w[:, None] * (P - (d - eps)))     # (q, K)
        info = np.einsum("ni,nj,nk->kij", X, X, w[:, None] * d)
        step = np.clip(np.linalg.solve(info, score.T[..., None])[..., 0], -5, 5)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta, np.exp(X @ beta.T) - eps


def freedman_lane(P: np.ndarray, w: np.ndarray, eps: float, group: np.ndarray, Z: np.ndarray,
                  n_perm: int, rng: np.random.Generator, chunk: int = 1000):
    """Studentised score statistic of ``group`` adjusted for ``Z`` and its Freedman–Lane null.

    Returns ``(s_obs, s_null, sd_fc)``: (K,), (n_perm, K) and (K,). The p-values come from
    the studentised statistic; ``sd_fc`` is the SD of the same null on the log2 fold-change
    scale, for reporting: each permuted score divided by the information of the group term
    (a one-step estimate of its coefficient under that permutation) and by ln 2.
    """
    _, mu0 = fit_log_eps(P, Z, w, eps)
    r = P - mu0
    wd = w[:, None] * (mu0 + eps)
    A = np.einsum("ni,nj,nk->kij", Z, Z, wd)
    b = np.einsum("ni,n,nk->ki", Z, group, wd)
    coef = np.linalg.solve(A, b[..., None])[..., 0]
    g_res = group[:, None] - Z @ coef.T                  # residualised group, (N, K)
    a = w[:, None] * g_res
    a2 = a ** 2
    info = np.einsum("nk,nk->k", wd, g_res ** 2)         # information of the group term

    def stat(res):
        u = np.einsum("nk,...nk->...k", a, res)
        v = np.einsum("nk,...nk->...k", a2, res ** 2)
        return u, u / np.sqrt(np.maximum(v, 1e-300))

    _, s_obs = stat(r)
    s_null = np.empty((n_perm, P.shape[1]))
    u_null = np.empty((n_perm, P.shape[1]))
    for start in range(0, n_perm, chunk):
        stop = min(start + chunk, n_perm)
        idx = np.argsort(rng.random((stop - start, P.shape[0])), axis=1)
        u_null[start:stop], s_null[start:stop] = stat(r[idx])
    sd_fc = u_null.std(axis=0, ddof=1) / np.maximum(info, 1e-300) / np.log(2)
    return s_obs, s_null, sd_fc


def standardised_means(beta: np.ndarray, Z: np.ndarray, w: np.ndarray, eps: float):
    """Each group's mean composition at the samples' own covariate values: the full model's
    prediction for every sample as if it were in group A (resp. B), weighted as LoC weights
    samples. Returns ``(m_A, m_B)``; log2((m_A + ε)/(m_B + ε)) equals the adjusted groupFC."""
    eta = Z @ beta[:, :-1].T                             # (N, K), group term excluded
    m_a = w @ (np.exp(eta + beta[:, -1]) - eps) / w.sum()
    m_b = w @ (np.exp(eta) - eps) / w.sum()
    return m_a, m_b


def group_share_explained(group: np.ndarray, Z: np.ndarray, w: np.ndarray) -> float:
    """Weighted R² of the group indicator on the covariates: how much of the group is
    predictable from them (near 1: the data cannot separate group from covariates)."""
    W = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(Z * W[:, None], group * W, rcond=None)
    res = group - Z @ coef
    mean = (w * group).sum() / w.sum()
    return 1.0 - (w * res ** 2).sum() / (w * (group - mean) ** 2).sum()
