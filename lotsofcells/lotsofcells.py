"""Main `lots_of_cells` function: differential abundance with the sample as the unit.

Two groups: log2 fold change of the √n-weighted mean per-sample proportions, tested
against every (or 20,000 random) relabelling of the samples; with fewer than 12 samples
in total, against the nulls of all levels pooled. More than two ordered
groups: slope of the same log2 group means along the group order, same null. With
covariates (two groups): the same statistic as a regression adjusted for them, tested by
Freedman–Lane permutation of the residuals (``_covariates.py``).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ._sample_level import (
    bootstrap_group_means,
    bootstrap_indices,
    group_weighted_means,
    perm_pmin,
    perm_pvalue,
    pooled_pvalue,
    relabellings,
    report_design,
    sample_count_matrix,
    sample_weights,
)
from ._covariates import (
    covariate_matrix,
    fit_log_eps,
    freedman_lane,
    group_share_explained,
    standardised_means,
)
from ._stats import _table
from ._utils import get_metadata

# Fixed design of the test (benchmarked in simulation_benchmark/plasmode)
N_RELABEL = 20_000      # every relabelling when there are at most this many, else this many random
N_BOOTSTRAP = 1_000     # sample-bootstrap resamples for the 95% CI
WEIGHT_CAP = 2.0        # sample weight √n, capped at 2 × the median weight
EPS_CELLS = 0.25        # stabiliser of the group means, in cells at the median sample size
POOLED_BELOW = 12       # two groups with fewer samples than this in total: null pooled across levels


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR. Equivalent to R p.adjust(., 'fdr')."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    # cummin from the right
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.clip(adj, 0, 1)
    return out


def lots_of_cells(
    sc_object,
    main_variable: str,
    subtype_variable: str,
    label_order: Sequence[str],
    sample_id: str,
    seed: Optional[int] = None,
    alternative: str = "two-sided",
    table: Optional[str] = None,
    plot: bool = True,
    verbose: bool = True,
    pdf_file: Optional[str] = None,
    covariates: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Differential abundance of cell types (or any covariable) between groups,
    with the sample as the unit of replication.

    Two groups (``label_order = [A, B]``), per covariable level k:

    - each sample s contributes its proportion p_sk = c_sk / n_s (no pseudocount),
      with weight w_s = √n_s capped at 2 × the median weight;
    - each group's composition is the weighted mean m_gk = Σ w_s p_sk / Σ w_s;
    - ``groupFC`` = log2((m_Ak + ε) / (m_Bk + ε)), with ε = ¼ / median(n_s), a
      quarter of a cell at the typical sample size. ε is the same for both
      groups, so it does not depend on which group has the smaller samples;
    - null: the same statistic under every relabelling of the samples across
      the two groups (exact when there are at most 20,000, otherwise 20,000
      random ones); p-value two-sided unless ``alternative`` says otherwise;
    - small cohorts (fewer than 12 samples in total, e.g. 5 vs 5, 3 vs 8): a
      level's own null has too few relabellings for small p-values (two-sided,
      at least 0.10 at 3 vs 3, 0.012 at 3 vs 6, 0.008 at 5 vs 5), so each
      level's fold change and null are divided by the SD of that null and the
      p-value is taken from the nulls of all levels pooled. This is
      approximate. In the plasmode benchmark (2 vs 2 to 5 vs 6, 3 vs 8) it
      kept the false-positive rate near 0.05 with equal cells per sample
      (0.047–0.059 for types below 0.3%), and at 5 vs 5 Benjamini–Hochberg
      found 1.7% of 2× changes where the per-level null found 0.1%. With
      unequal group sizes where the smaller group also has fewer cells per
      sample (half, in the benchmark) it is liberal for rare types (0.06–0.09
      at p < 0.05; the per-level null reaches 0.07 there);
    - 95% CI: 1,000 bootstrap resamples of the samples within each group.

    The mean of c/n is the cell type's proportion whatever the sample size, so
    groups that differ in cells per sample (depth, tissue area) are compared
    without bias, also for rare cell types.

    More than two ordered groups (``label_order`` = [G_0, …, G_{K−1}]): the same
    group means give L_gk = log2(m_gk + ε), and ``trendFC`` is the least-squares
    slope of L_gk on the group position g = 0 … K−1, every group counting
    equally: a log2 fold change per step along ``label_order`` (positive =
    increasing). It equals a weighted mean of the fold changes between
    neighbouring groups (weights ½, ½ for 3 groups; 0.3, 0.4, 0.3 for 4), so a
    single reversed step weakens the trend without hiding it; with 3 groups the
    slope is half the last-vs-first log2 fold change. Same relabelling null and
    bootstrap as for two groups; the null is not pooled, as three or more groups
    give enough relabellings (1,680 for three groups of 3).

    Covariates (two groups): the statistic above is the two-group case of a
    regression of the raw proportions, log(μ_sk + ε) = β_0 + β·group_s +
    γ·covariates_s, with the same weights and ε, fitted by quasi-likelihood
    (variance μ + ε). Its estimating equations stay linear in c/n, so the fit is
    unbiased whatever the cells per sample. ``groupFC`` becomes the covariate-
    adjusted log2 fold change β / ln 2. Freely relabelling samples would break
    the link between group and covariates, so the null is Freedman–Lane: the
    covariates-only model is fitted, its residuals are shuffled among samples
    (20,000 times) and added back to the fitted values, and a studentised score
    statistic of the group is recomputed. This test is approximate rather than
    exact. In a benchmark with group strongly confounded with age (OneK1K, 18–22
    years apart, 5–100 samples per group) it kept the mean false-positive rate at
    0.05–0.075, also when the older group had half the cells per sample. Single
    types stayed above that (up to 0.19 at 100 samples per group with 22 years
    between the groups), consistent with an age effect that is not linear; such a
    covariate can be given a curved form (see ``covariates``).

    Parameters
    ----------
    sc_object
        AnnData / SpatialData / MuData / pandas.DataFrame.
    main_variable
        Column in ``.obs`` (or DataFrame) with the grouping (e.g. ``"condition"``).
    subtype_variable
        Column with the covariable to test (e.g. ``"cell_type"``).
    label_order
        Labels of ``main_variable`` to compare, in order. Two labels: groupFC is
        ``label_order[0]`` vs ``label_order[1]``. More than two: ordered groups.
        An entry may be a list of labels, merged into one group.
    sample_id
        Column with the sample (donor, section) of each cell. Every group needs
        at least two samples; each sample must belong to one group.
    seed
        Random seed (random relabellings and bootstrap).
    alternative
        ``"two-sided"`` (default), ``"greater"`` or ``"less"``: direction of
        ``label_order[0]`` vs ``label_order[1]`` (for >2 groups, an increasing
        trend). One-sided only when the direction was specified beforehand.
    table
        For SpatialData/MuData with multiple tables/modalities.
    plot
        Two groups: draw the abundance plot.
    verbose
        Print the design: samples per group, number of relabellings and the
        smallest achievable p-value.
    pdf_file
        Also save the plot to this PDF.
    covariates
        Columns to adjust for (two groups only), e.g. ``["age", "sex", "batch"]``.
        Each must be constant within a sample and have no missing values.
        Numeric columns enter linearly (standardised); other columns are
        categorical (one indicator per level, first level as reference). A
        covariate with a curved effect (e.g. age on naive T cells) can be given
        as several columns (age, age²) or binned.

    Returns
    -------
    pandas.DataFrame, one row per covariable level. Two groups: ``groupFC``,
    ``percent_in_<A>``, ``percent_in_<B>`` (weighted mean proportions),
    ``p.adj`` (Benjamini–Hochberg), ``sd.null`` (SD of the permutation null),
    ``CI95low``, ``CI95high`` and ``p.val``. ``result.attrs`` holds ``p_min``
    (smallest achievable p-value), ``n_perms``, ``exact``, ``pooled_null``
    (True when the null was pooled across levels), ``alternative`` and
    ``epsilon``. More than two groups: ``trendFC`` and ``percent_in_<group>``
    for every group, then the same columns and attrs. With covariates: ``groupFC`` is adjusted,
    ``percent_in_<A>``/``<B>`` are standardised compositions (each group's
    prediction at every sample's own covariates, weighted as above, so groupFC =
    log2 of their ratio), ``sd.null`` is the SD of the Freedman–Lane null on the
    log2 fold-change scale (p-values come from its studentised version), and attrs add ``covariates`` (design columns), ``r2_group_on_covariates`` and
    ``method``.
    """
    metadata = get_metadata(sc_object, table=table)
    for col in (main_variable, subtype_variable, sample_id):
        if col not in metadata.columns:
            raise ValueError(f"Column {col!r} not found in the metadata.")

    main_vals = metadata[main_variable].astype(str).to_numpy()

    if len(label_order) < 2:
        raise ValueError("label_order must have at least 2 entries.")

    # Two groups given as lists of labels: merge each list into one group
    if isinstance(label_order[0], list) or isinstance(label_order[1], list):
        if verbose:
            print("Multiple sub-groups detected.")
        group_1 = np.array(label_order[0]).astype(str)
        group_2 = np.array(label_order[1]).astype(str)
        metadata = metadata.loc[np.isin(main_vals, np.concatenate([group_1, group_2]))].copy()
        main_vals = metadata[main_variable].astype(str).to_numpy()
        label_1 = "loc_group_one [" + " ".join(group_1) + "]"
        label_2 = "loc_group_two [" + " ".join(group_2) + "]"
        metadata["loc_tmp_group"] = np.where(np.isin(main_vals, group_1), label_1, label_2)
        main_variable = "loc_tmp_group"
        main_vals = metadata[main_variable].astype(str).to_numpy()
        label_order = [label_1, label_2]

    if isinstance(covariates, str):
        covariates = [covariates]
    covariates = list(covariates or [])
    for col in covariates:
        if col not in metadata.columns:
            raise ValueError(f"Covariate column {col!r} not found in the metadata.")
        if col in (main_variable, subtype_variable, sample_id):
            raise ValueError(f"Covariate {col!r} is also the group, covariable or sample column.")
    if covariates and len(label_order) > 2:
        raise NotImplementedError("Covariates are supported for two groups; for ordered groups, "
                                  "compare pairs of groups or stratify by the covariate.")

    if not all(l in np.unique(main_vals) for l in label_order):
        missing = [l for l in label_order if l not in np.unique(main_vals)]
        raise ValueError(f"Some groups in label_order not found in data: {missing}")

    mask = np.isin(main_vals, list(label_order))
    metadata = metadata.loc[mask].copy()
    groups = metadata[main_variable].astype(str).to_numpy()
    covariable = metadata[subtype_variable].astype(str).to_numpy()
    samples = metadata[sample_id].astype(str).to_numpy()
    common = dict(groups=groups, covariable=covariable, samples=samples,
                  label_order=list(label_order), alternative=alternative,
                  seed=seed, verbose=verbose)
    if len(label_order) > 2:
        return _trend_test(**common)
    if covariates:
        return _covariate_test(**common, subtype_variable=subtype_variable, plot=plot,
                               pdf_file=pdf_file, metadata=metadata, sample_id=sample_id,
                               covariates=covariates)
    return _two_group_test(**common, subtype_variable=subtype_variable,
                           plot=plot, pdf_file=pdf_file)


def _two_group_test(groups, covariable, samples, label_order, alternative, seed,
                    verbose, subtype_variable, plot, pdf_file):
    indexes = list(_table(groups, covariable).columns)
    counts, _, group_idx, n_s = sample_count_matrix(
        groups, samples, covariable, label_order, indexes,
    )
    w = sample_weights(n_s, "sqrt", WEIGHT_CAP)
    props = counts / n_s[:, np.newaxis]                   # raw per-sample proportions
    eps = EPS_CELLS / float(np.median(n_s))

    def fc_of(means):
        return np.log2((means[0] + eps) / (means[1] + eps))

    rng = np.random.default_rng(seed)
    composition = group_weighted_means(group_idx[np.newaxis, :], props, w, 2)
    obs_fc = fc_of(composition)[0]
    assign, exact = relabellings(group_idx, N_RELABEL, N_RELABEL, rng)
    null_fc = fc_of(group_weighted_means(assign, props, w, 2))
    n_perms = assign.shape[0]

    sizes = np.bincount(group_idx, minlength=2)
    mirror_tie = sizes[0] == sizes[1] and alternative == "two-sided"
    # Small cohorts: each level's own exact null is too coarse (p ≥ 0.10 at 3 vs 3,
    # 0.012 at 3 vs 6), so the p-values come from the nulls of all levels pooled,
    # each standardised. Below 12 samples there are at most 462 relabellings.
    pooled = exact and sizes.sum() < POOLED_BELOW
    if pooled:
        p_vals, n_pooled = pooled_pvalue(null_fc, obs_fc, alternative)
        p_min = perm_pmin(n_perms * max(n_pooled, 1), True, mirror_tie=mirror_tie)
    else:
        p_vals, n_pooled = perm_pvalue(null_fc, obs_fc, exact, alternative), 0
        p_min = perm_pmin(n_perms, exact, mirror_tie=mirror_tie)
    p_adj = _bh_fdr(p_vals)
    report_design(label_order, group_idx, n_perms, exact, p_min, verbose,
                  pooled_levels=n_pooled)

    boot_rng = np.random.default_rng(None if seed is None else int(seed) + 7919)
    boot_idx = bootstrap_indices(group_idx, N_BOOTSTRAP, boot_rng)
    boot_fc = fc_of(bootstrap_group_means(boot_idx, group_idx, props, w, 2))

    table_results = pd.DataFrame(
        {
            "groupFC": obs_fc,
            f"percent_in_{label_order[0]}": np.round(composition[0, 0], 3),
            f"percent_in_{label_order[1]}": np.round(composition[1, 0], 3),
            "p.adj": np.round(p_adj, 5),
            "sd.null": null_fc.std(axis=0, ddof=1),
            "CI95low": np.quantile(boot_fc, 0.025, axis=0),
            "CI95high": np.quantile(boot_fc, 0.975, axis=0),
            "p.val": np.round(p_vals, 5),
        },
        index=indexes,
    )
    # one value per test, not per row: kept in attrs (and printed when verbose)
    table_results.attrs.update(alternative=alternative, exact=exact, p_min=p_min,
                               n_perms=n_perms, epsilon=eps, pooled_null=bool(pooled))

    if plot:
        try:
            from .plots import plot_abundance_test
            plot_abundance_test(table_results, subtype_variable=subtype_variable,
                                pdf_file=pdf_file)
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"(Plot skipped: {e})")
    return table_results


def _covariate_test(groups, covariable, samples, label_order, alternative, seed, verbose,
                    subtype_variable, plot, pdf_file, metadata, sample_id, covariates):
    """Two groups adjusted for covariates: regression of the raw proportions (log(μ + ε)
    link, LoC's weights) and Freedman–Lane permutation of the covariates-only residuals."""
    indexes = list(_table(groups, covariable).columns)
    counts, order, group_idx, n_s = sample_count_matrix(
        groups, samples, covariable, label_order, indexes,
    )
    Z, z_names = covariate_matrix(metadata, sample_id, order, covariates)
    w = sample_weights(n_s, "sqrt", WEIGHT_CAP)
    props = counts / n_s[:, np.newaxis]                   # raw per-sample proportions
    eps = EPS_CELLS / float(np.median(n_s))
    g = (group_idx == 0).astype(float)                    # 1 = label_order[0]: groupFC is A vs B
    X = np.column_stack([Z, g])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("The covariates are collinear with each other or with the groups "
                         f"(design columns: {z_names[1:]}); drop or merge some of them.")

    beta, _ = fit_log_eps(props, X, w, eps)
    obs_fc = beta[:, -1] / np.log(2)
    m_a, m_b = standardised_means(beta, Z, w, eps)

    rng = np.random.default_rng(seed)
    s_obs, s_null, sd_fc = freedman_lane(props, w, eps, g, Z, N_RELABEL, rng)
    p_vals = perm_pvalue(s_null, s_obs, False, alternative)
    p_adj = _bh_fdr(p_vals)
    p_min = perm_pmin(N_RELABEL, False)
    r2 = group_share_explained(g, Z, w)
    if verbose:
        sizes = ", ".join(f"{l}: {int((group_idx == k).sum())}" for k, l in enumerate(label_order))
        print(f"Covariate-adjusted test (Freedman–Lane, {N_RELABEL:,} residual shuffles) — "
              f"samples per group ({sizes}); covariates: {', '.join(z_names[1:])}; "
              f"group explained by the covariates: R² = {r2:.2f}; smallest p = {p_min:.2g}")
        if r2 > 0.8:
            print("  ⚠ The groups are largely predictable from the covariates; little information "
                  "is left to separate them, so power will be low.")
        if np.bincount(group_idx).min() < 10:
            print("  Note: with fewer than 10 samples per group the adjusted p-values are "
                  "approximate (slightly liberal in benchmarks).")

    boot_rng = np.random.default_rng(None if seed is None else int(seed) + 7919)
    boot_idx = bootstrap_indices(group_idx, N_BOOTSTRAP, boot_rng)
    boot_fc = np.full((N_BOOTSTRAP, len(indexes)), np.nan)
    for b, idx in enumerate(boot_idx):                    # covariates travel with their samples
        Xb = X[idx]
        if np.linalg.matrix_rank(Xb) < X.shape[1]:        # e.g. a category absent from the resample
            continue
        try:
            bb, _ = fit_log_eps(props[idx], Xb, w[idx], eps, beta0=beta)
            boot_fc[b] = bb[:, -1] / np.log(2)
        except np.linalg.LinAlgError:
            continue

    table_results = pd.DataFrame(
        {
            "groupFC": obs_fc,
            f"percent_in_{label_order[0]}": np.round(m_a, 3),
            f"percent_in_{label_order[1]}": np.round(m_b, 3),
            "p.adj": np.round(p_adj, 5),
            "sd.null": sd_fc,                             # log2 FC scale, as without covariates
            "CI95low": np.nanquantile(boot_fc, 0.025, axis=0),
            "CI95high": np.nanquantile(boot_fc, 0.975, axis=0),
            "p.val": np.round(p_vals, 5),
        },
        index=indexes,
    )
    table_results.attrs.update(alternative=alternative, exact=False, p_min=p_min,
                               n_perms=N_RELABEL, epsilon=eps, pooled_null=False,
                               covariates=z_names[1:],
                               r2_group_on_covariates=float(r2),
                               method="covariate-adjusted (Freedman–Lane)")
    if plot:
        try:
            from .plots import plot_abundance_test
            plot_abundance_test(table_results, subtype_variable=subtype_variable,
                                pdf_file=pdf_file)
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"(Plot skipped: {e})")
    return table_results


def _trend_test(groups, covariable, samples, label_order, alternative, seed, verbose):
    """>2 ordered groups with the sample as the unit.

    Per covariable level: L_g = log2(m_g + ε) for each group g (m_g and ε as in
    the two-group test), and ``trendFC`` = the least-squares slope of L_g on the
    group position 0, 1, …, K−1, every group counting equally:
    Σ x_g L_g / Σ x_g², x_g = g − (K−1)/2. Equivalently a weighted mean of the
    log2 fold changes between neighbouring groups, d_g = L_{g+1} − L_g, with
    weights ∝ (g+1)(K−1−g) (½, ½ for 3 groups; 0.3, 0.4, 0.3 for 4). Null:
    relabellings of the samples across the groups; CI: samples resampled
    within groups.
    """
    n_groups = len(label_order)
    indexes = list(_table(groups, covariable).columns)
    counts, _, group_idx, n_s = sample_count_matrix(
        groups, samples, covariable, label_order, indexes,
    )
    w = sample_weights(n_s, "sqrt", WEIGHT_CAP)
    props = counts / n_s[:, np.newaxis]                   # raw per-sample proportions
    eps = EPS_CELLS / float(np.median(n_s))
    x = np.arange(n_groups) - (n_groups - 1) / 2
    x = x / (x ** 2).sum()

    def slope_of(means):                                  # (K, N, k) → (N, k)
        return np.einsum("g,gnk->nk", x, np.log2(means + eps))

    rng = np.random.default_rng(seed)
    composition = group_weighted_means(group_idx[np.newaxis, :], props, w, n_groups)
    obs = slope_of(composition)[0]
    assign, exact = relabellings(group_idx, N_RELABEL, N_RELABEL, rng)
    null = slope_of(group_weighted_means(assign, props, w, n_groups))
    n_perms = assign.shape[0]

    p_vals = perm_pvalue(null, obs, exact, alternative)
    p_adj = _bh_fdr(p_vals)
    # Reversing the group order is itself a relabelling when the group sizes
    # are mirror-symmetric; it flips the sign of the slope, so it ties two-sided.
    sizes = np.bincount(group_idx)
    p_min = perm_pmin(n_perms, exact,
                      mirror_tie=alternative == "two-sided"
                      and np.array_equal(sizes, sizes[::-1]))
    report_design(label_order, group_idx, n_perms, exact, p_min, verbose)

    boot_rng = np.random.default_rng(None if seed is None else int(seed) + 7919)
    boot_idx = bootstrap_indices(group_idx, N_BOOTSTRAP, boot_rng)
    boot = slope_of(bootstrap_group_means(boot_idx, group_idx, props, w, n_groups))

    df = pd.DataFrame({"trendFC": obs}, index=indexes)
    for k, label in enumerate(label_order):
        df[f"percent_in_{label}"] = np.round(composition[k, 0], 3)
    df["p.adj"] = np.round(p_adj, 5)
    df["sd.null"] = null.std(axis=0, ddof=1)
    df["CI95low"] = np.quantile(boot, 0.025, axis=0)
    df["CI95high"] = np.quantile(boot, 0.975, axis=0)
    df["p.val"] = np.round(p_vals, 5)
    df.attrs.update(alternative=alternative, exact=exact, p_min=p_min,
                    n_perms=n_perms, epsilon=eps, pooled_null=False)
    return df
