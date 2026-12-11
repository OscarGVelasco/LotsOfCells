"""Tests of the covariate-adjusted test (lots_of_cells(..., covariates=[...])).

    python test_covariates.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import lotsofcells as loc
from lotsofcells._covariates import covariate_matrix, fit_log_eps, standardised_means
from lotsofcells._sample_level import sample_count_matrix, sample_weights
from lotsofcells.lotsofcells import EPS_CELLS, WEIGHT_CAP

TYPES = ["T_naive", "T_memory", "B", "NK", "Mono", "rare"]


def make_cells(n_per_group=15, confounded=True, effect=0.0, half_depth_b=False, seed=1):
    """One row per cell. Age lowers T_naive (log-linear); group B is older when confounded;
    `effect` multiplies the B share of 'B' cells by exp(effect)."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    if confounded:
        age = np.r_[rng.uniform(20, 55, n_per_group), rng.uniform(45, 85, n_per_group)]
    else:
        age = rng.uniform(20, 85, n)
    group = np.r_[["A"] * n_per_group, ["B"] * n_per_group]
    sex = rng.choice(["female", "male"], n)
    rows = []
    for s in range(n):
        base = np.array([0.20, 0.25, 0.10, 0.12, 0.31, 0.02])
        base[0] *= np.exp(-0.035 * (age[s] - 50))                 # strong age effect
        if group[s] == "B":
            base[2] *= np.exp(effect)
        base *= np.exp(rng.normal(0, 0.25, len(base)))             # donor variability
        p = base / base.sum()
        depth = int(rng.integers(800, 2500) * (0.5 if half_depth_b and group[s] == "B" else 1))
        counts = rng.multinomial(depth, p)
        for t, c in zip(TYPES, counts):
            rows += [(f"s{s:02d}", group[s], t, age[s], sex[s])] * int(c)
    return pd.DataFrame(rows, columns=["sample", "group", "cell_type", "age", "sex"])


def run(df, **kw):
    return loc.lots_of_cells(df, "group", "cell_type", ["B", "A"], "sample", seed=3,
                             plot=False, verbose=False, **kw)


def test_reduces_to_loc():
    """Without covariates the regression gives LoC's groupFC exactly."""
    df = make_cells(confounded=False)
    res = run(df)
    types = list(res.index)
    counts, order, gidx, n_s = sample_count_matrix(df.group.to_numpy(), df["sample"].to_numpy(),
                                                   df.cell_type.to_numpy(), ["B", "A"], types)
    w = sample_weights(n_s, "sqrt", WEIGHT_CAP)
    eps = EPS_CELLS / np.median(n_s)
    X = np.column_stack([np.ones(len(gidx)), (gidx == 0).astype(float)])
    beta, _ = fit_log_eps(counts / n_s[:, None], X, w, eps)
    assert np.allclose(beta[:, 1] / np.log(2), res["groupFC"].to_numpy(), atol=1e-10)


def test_confounding_removed():
    """Group B is older; age, not group, lowers naive T cells."""
    df = make_cells(n_per_group=20, confounded=True)
    raw, adj = run(df), run(df, covariates=["age"])
    assert raw.loc["T_naive", "p.val"] < 0.001, raw.loc["T_naive"]
    assert adj.loc["T_naive", "p.val"] > 0.05, adj.loc["T_naive"]
    assert abs(adj.loc["T_naive", "groupFC"]) < 0.3 * abs(raw.loc["T_naive", "groupFC"])
    assert adj.attrs["covariates"] == ["age"]
    assert adj.attrs["method"].startswith("covariate-adjusted")
    assert adj.attrs["r2_group_on_covariates"] > 0.4


def test_true_effect_kept():
    """A real group effect survives adjustment, with the age confounding and half depth in B."""
    df = make_cells(n_per_group=20, confounded=True, effect=np.log(2), half_depth_b=True)
    adj = run(df, covariates=["age", "sex"])
    assert adj.loc["B", "p.val"] < 0.01, adj.loc["B"]
    assert 0.6 < adj.loc["B", "groupFC"] < 1.4               # B vs A, truth log2(2) = 1
    assert adj.loc["B", "CI95low"] < 1 < adj.loc["B", "CI95high"]
    assert adj.attrs["covariates"] == ["age", "sex[male]"]


def test_sd_null_on_fc_scale():
    """sd.null with covariates is on the log2 FC scale, as without them (the plot draws it as
    ± sd.null around 0). It used to be the SD of the studentised statistic, about 1 for every
    type, so significant fold changes fell inside the band. Unrelated covariates leave it close
    to the unadjusted one; age, which drives T_naive, narrows T_naive's null."""
    df = make_cells(n_per_group=10, confounded=False, effect=np.log(2))
    raw, adj = run(df), run(df, covariates=["age", "sex"])
    ratio = (adj["sd.null"] / raw["sd.null"]).drop("T_naive")
    assert ratio.between(0.6, 1.6).all(), ratio
    assert adj.loc["T_naive", "sd.null"] < 0.7 * raw.loc["T_naive", "sd.null"]
    assert adj["sd.null"].max() < 0.5, adj["sd.null"]
    assert adj.loc["B", "p.val"] < 0.01 and abs(adj.loc["B", "groupFC"]) > 2 * adj.loc["B", "sd.null"]


def test_standardised_composition():
    df = make_cells()
    counts, order, gidx, n_s = sample_count_matrix(df.group.to_numpy(), df["sample"].to_numpy(),
                                                   df.cell_type.to_numpy(), ["B", "A"], TYPES)
    Z, _ = covariate_matrix(df, "sample", order, ["age"])
    w = sample_weights(n_s, "sqrt", WEIGHT_CAP)
    eps = EPS_CELLS / np.median(n_s)
    X = np.column_stack([Z, (gidx == 0).astype(float)])
    beta, _ = fit_log_eps(counts / n_s[:, None], X, w, eps)
    m_a, m_b = standardised_means(beta, Z, w, eps)
    assert np.allclose(np.log2((m_a + eps) / (m_b + eps)), beta[:, -1] / np.log(2), atol=1e-10)


def test_validation():
    df = make_cells()
    bad = df.copy()
    bad.loc[bad.index[:5], "age"] = 99                          # varies within sample s00
    for frame, cov, err in [(bad, ["age"], ValueError),
                            (df.assign(age=np.where(df.index < 3, np.nan, df.age)), ["age"], ValueError),
                            (df.assign(g2=df.group), ["g2"], ValueError),          # = the group
                            (df.assign(const=1.0), ["const"], ValueError),
                            (df, ["missing_column"], ValueError)]:
        try:
            run(frame, covariates=cov)
        except err:
            continue
        raise AssertionError(f"no {err.__name__} for covariates={cov}")
    three = df.assign(group=np.where(df["sample"] < "s10", "C", df.group))
    try:
        loc.lots_of_cells(three, "group", "cell_type", ["A", "B", "C"], "sample",
                          plot=False, verbose=False, covariates=["age"])
    except NotImplementedError:
        pass
    else:
        raise AssertionError("covariates with >2 groups should not run")


def test_string_covariate_and_none():
    df = make_cells(confounded=False)
    a = run(df, covariates="age")                               # a single name works
    assert a.attrs["covariates"] == ["age"]
    b = run(df, covariates=None)
    assert "covariates" not in b.attrs


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
