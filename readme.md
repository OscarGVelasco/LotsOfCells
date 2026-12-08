# lotsOfCells

Proportion-test statistics and visualisation on single-cell metadata. A
simple Python package for single-cell metadata exploration, built on the
**scanpy / AnnData** stack and natively compatible with **spatial
transcriptomics** (`spatialdata`, `mudata`) — any object that exposes its
metadata via `.obs`.

### Installation

Install the latest release from PyPI:

```bash
pip install lotsofcells
```

Or install the development version directly from GitHub:

```bash
pip install git+https://github.com/OscarGVelasco/LotsOfCells.git
```

Optional extras for spatial transcriptomics and multi-modal data:

```bash
pip install "lotsofcells[scanpy,spatial,mudata]"
```

### How to cite

A pre-print describing the statistical tests and showing example use on a
public lung adenocarcinoma dataset is available at
[https://doi.org/10.1101/2024.05.23.595582](https://doi.org/10.1101/2024.05.23.595582):

```
Óscar González-Velasco; lotsOfCells: data visualization and statistics of
single cell metadata. bioRxiv 2024.05.23.595582;
doi: https://doi.org/10.1101/2024.05.23.595582
```

### Updates

* **Unreleased**
  - New `covariates=[...]` argument: the two-group test adjusted for
    sample-level covariates (age, sex, batch, …), as a regression of the raw
    proportions tested by Freedman–Lane permutation; see
    [Adjusting for covariates](#adjusting-for-covariates-two-conditions).
  - Small cohorts: with fewer than 12 samples in total (e.g. 5 vs 5, 3 vs 8),
    the p-values come from the permutation null pooled across cell types, each
    type's null standardised by its own SD. The smallest achievable p-value
    drops from 0.10 to 2 / (20 × number of types) at 3 vs 3, and
    Benjamini–Hochberg can make calls at 5 vs 5 (see
    [small cohorts](#small-cohorts)). It replaces the
    Westfall–Young maxT column `p.adj.fwer` of earlier development versions;
    `result.attrs["pooled_null"]` says when it was used.
  - `lots_of_cells` is one sample-level test, with no alternative modes (see
    [Differential proportion test](#differential-proportion-test--two-conditions)).
    Each sample's proportions are used as they are, c/n, without a per-sample
    pseudocount; groups are √n-weighted means; the stabiliser ε = ¼ cell at the
    median sample size is added once to both group means. The earlier per-sample
    pseudocount (c + ¼)/(n + ½) with an arcsin-sqrt transform made samples with
    fewer cells look enriched in rare cell types: in the plasmode benchmark the
    false-positive rate for types below 0.3% rose to 0.10 at 100 vs 100 donors when
    one group had half the cells; it is now 0.05 at every cohort size.
  - `sample_id` is required. Removed arguments: `method` (the cell-level
    Monte-Carlo test is gone), `weights`, `weight_cap`, `permutations`,
    `max_exact`, `n_bootstrap` and `n_cores`; the test uses the benchmarked
    settings (√n weights capped at 2× the median, 20,000 relabellings, 1,000
    bootstrap resamples).
  - `groupFC` is the log2 fold change of the proportions (it was on the
    arcsin-sqrt scale, about half the fold change for rare types). The column
    `sd.montecarlo` is now `sd.null`.
  - The smallest achievable p-value and the number of relabellings are in
    `result.attrs["p_min"]` and `result.attrs["n_perms"]` instead of two columns
    repeated on every row.
  - More than two ordered groups: the Goodman–Kruskal gamma rank correlation
    (`groupGammaCor`) is replaced by `trendFC`, the slope of the log2 group means
    along `label_order` (see
    [more than two conditions](#differential-proportion-test--more-than-two-conditions)).
    Gamma ranked each sample's (c + ¼)/(n + ½), so samples with fewer cells ranked
    higher among those with no cells of a rare type: when cells per donor fell
    along the order, false positives for types below 0.3% reached 0.24 (4 groups,
    50 donors each); the trend test stays at 0.05.
  - `entropy_score` has a sample-level permutation test as well
    (`method="sample_permutation"`, default when `sample_id` is given).
  - `bar_chart` with `sample_id`: bars are labelled with the sample name only;
    labels shrink, turn vertical and are thinned when there are many samples,
    and the default figure widens with the number of bars.
  - Exact permutation p-values count the observed labelling once
    (`gene_source_score`); Monte-Carlo p-values can no longer be 0.

* **v0.3.0**
  - Native AnnData / SpatialData / MuData support — pass the object directly,
    metadata is read from `.obs`.
  - Added an option to save any plot to PDF via `pdf_file="file.pdf"`.
  - Customisable colour palettes for bar, waffle, polar, and density plots.
  - Density ridge plots support both `.obs` columns and gene/feature
    expression (looked up in `adata.X`).
  - Differential proportion barplots are sorted by fold-change.

# Introduction

Single-cell sequencing unveils a treasure trove into the biological and
molecular characteristics of samples. `lotsOfCells` is a Python package
designed to explore the intricate landscape of phenotype data within
single-cell and spatial studies. An archetypal use is testing differences
in cell-type proportions between conditions, but it generalises to any
covariate: for example, testing whether a specific cell-type or class
proportion is dependent on sequencing date as a quality check.

### Overview of tests and visualisations

`lotsOfCells` exposes these top-level functions:

| Statistics            | Visualisation           | Helpers        |
| --------------------- | ----------------------- | -------------- |
| `lots_of_cells`       | `bar_chart`             | `get_metadata` |
| `entropy_score`       | `waffle_chart`          | `get_palette`  |
| `gene_source_score`   | `polar_chart`           |                |
|                       | `density_chart`         |                |
|                       | `dynamics_chart`        |                |
|                       | `plot_abundance_test`   |                |
|                       | `gene_source_boxplot`   |                |
|                       | `gene_source_bar_chart` |                |

# Manual

`lotsOfCells` accepts an `AnnData`, `SpatialData`, `MuData`, or a plain
`pandas.DataFrame` containing the metadata. All visualisation and test
functions share the same first arguments:

- `sc_object`: an `AnnData` (or `SpatialData` / `MuData`), or a
  `pandas.DataFrame` with the metadata.
- `main_variable`: name of the column with the main class variable
  (e.g. condition, treatment, tissue).
- `subtype_variable`: name of the column with the sub-class variable
  (e.g. cell type, sequencing date, cluster).
- `sample_id`: name of the column with the sample / patient identifier.
  Required by `lots_of_cells` and `gene_source_score`, whose tests relabel
  samples, not cells; optional for `entropy_score` and the plots, which then
  show each sample.
- `pdf_file` *(optional)*: path to a PDF file. If given, the plot is also
  saved to disk via `fig.savefig(..., bbox_inches="tight")`.

For spatial transcriptomics or multi-modal objects with multiple tables,
pass `table="<table_or_modality_name>"` so the right `.obs` is picked.

### Example dataset

We will construct a simulated dataset of single-cell metadata consisting of
six samples with two conditions (mutant and wild type), four cell types
(A, B, C, D) and three time points simulating treatment (0h, 2h, 4h):

```python
import numpy as np
import pandas as pd
import anndata as ad
import lotsofcells as loc

rng = np.random.default_rng(0)

sample_blocks = [
    ("A", "time 0h", "wt",  [("CellTypeA", 700),  ("CellTypeB", 300),
                              ("CellTypeC", 500),  ("CellTypeD", 1000)]),
    ("B", "time 0h", "mut", [("CellTypeA", 1700), ("CellTypeB", 350),
                              ("CellTypeC", 550),  ("CellTypeD", 800)]),
    ("C", "time 2h", "wt",  [("CellTypeA", 1200), ("CellTypeB", 200),
                              ("CellTypeC", 420),  ("CellTypeD", 800)]),
    ("D", "time 2h", "mut", [("CellTypeA", 500),  ("CellTypeB", 1000),
                              ("CellTypeC", 10),   ("CellTypeD", 1200)]),
    ("E", "time 4h", "wt",  [("CellTypeA", 550),  ("CellTypeB", 990),
                              ("CellTypeC", 10),   ("CellTypeD", 1100)]),
    ("F", "time 4h", "mut", [("CellTypeA", 1350), ("CellTypeB", 590),
                              ("CellTypeC", 300),  ("CellTypeD", 600)]),
]
rows = []
for sample, t, cond, parts in sample_blocks:
    for ct, n in parts:
        rows.extend([(sample, ct, t, cond)] * n)
meta = pd.DataFrame(rows, columns=["sample", "cell_type", "times", "condition"])
meta.head()
```

You can use `meta` directly or wrap it in an `AnnData`. Here the `AnnData` also
gets a small simulated expression matrix (three genes, with `INSR` higher in
the mutant cells of `CellTypeB`), used by the gene-level examples below:

```python
genes = ["INSR", "CD3E", "MS4A1"]
X = rng.poisson(1.0, size=(len(meta), len(genes))).astype(np.float32)
boost = ((meta["condition"] == "mut") & (meta["cell_type"] == "CellTypeB")).to_numpy()
X[boost, 0] += rng.poisson(3.0, size=boost.sum())

adata = ad.AnnData(X, obs=meta.copy())
adata.obs_names = adata.obs_names.astype(str)
adata.var_names = genes
```

Every plot and test below works identically on `meta` and `adata`.

The functions below accept an optional `subtype_only` argument to focus
the visualisation on a single class from `subtype_variable` (useful when
you want, for instance, to display the proportion of one specific cell
type across conditions).

### Barplots

Barplots are arranged so that the class with the largest average
proportion sits at the bottom of the stack, which makes the smaller
groups easier to compare at the top.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# A. All cells together per group
loc.bar_chart(meta, main_variable="condition",
              subtype_variable="cell_type", ax=axes[0, 0])

# B. One stacked bar per sample, grouped by condition
loc.bar_chart(meta, main_variable="condition", subtype_variable="cell_type",
              sample_id="sample", ax=axes[0, 1])

# C. One class only, per sample
loc.bar_chart(meta, main_variable="condition", subtype_variable="cell_type",
              sample_id="sample", subtype_only="CellTypeD", ax=axes[1, 0])

# D. Distribution of time-points by condition
loc.bar_chart(meta, main_variable="condition",
              subtype_variable="times", ax=axes[1, 1])

plt.tight_layout()
```

The `subtype_variable` does not have to be a cell type. Switching it to a
covariate such as time points lets you investigate how strongly a
covariate contributes to the main condition, which is a useful quality
check for time points, sequencing dates, or tissues of origin.

### Contribution of a class to the global population

If you want to visualise how each sample contributes to the overall
proportion of a class (for example, how much each sample contributes to a
specific cell type within a condition), pass `contribution=True`. Each
sample is then rendered as a different shade of its cell-type colour:

```python
loc.bar_chart(meta, main_variable="condition", subtype_variable="cell_type",
              sample_id="sample", contribution=True)

loc.bar_chart(meta, main_variable="times", subtype_variable="cell_type",
              sample_id="sample", contribution=True)
```

### Waffle plots

Waffle plots are easier to read than barplots when proportions are small.
Each tile represents 1% of the population:

```python
# A. All cells together per group
loc.waffle_chart(meta, main_variable="condition",
                 subtype_variable="cell_type")

# B. One waffle per sample
loc.waffle_chart(meta, main_variable="condition",
                 subtype_variable="cell_type", sample_id="sample")

# C. A specific class only, per sample
loc.waffle_chart(meta, main_variable="condition",
                 subtype_variable="cell_type",
                 sample_id="sample", subtype_only="CellTypeD")

# D. A specific class only, samples pooled by condition
loc.waffle_chart(meta, main_variable="condition",
                 subtype_variable="cell_type",
                 subtype_only="CellTypeD")
```

### Density ridge plots

To visualise a numerical variable over groups and sub-categories, use
`density_chart`. Pass the name of the column in `.obs` (or in a
`DataFrame`) through `numerical_variable`. The function draws one ridge
per `subtype_variable × main_variable` (and per sample when `sample_id` is
provided):

```python
# Simulate the number of RNA features detected per cell
mut_mask = meta["condition"] == "mut"
meta["n_features_RNA"] = np.where(
    mut_mask,
    np.abs(rng.normal(loc=3200, scale=800, size=len(meta))),
    np.abs(rng.normal(loc=2000, scale=400, size=len(meta))),
)

# A. All cells per group
loc.density_chart(meta, main_variable="condition",
                  subtype_variable="cell_type",
                  numerical_variable="n_features_RNA")

# B. Per individual sample
loc.density_chart(meta, main_variable="condition",
                  subtype_variable="cell_type",
                  numerical_variable="n_features_RNA",
                  sample_id="sample")
```

When `sc_object` is an `AnnData`, `numerical_variable` can also be a
gene/feature name. The values are looked up in `adata.X` and aligned to
the metadata index, so you can plot a gene's expression across cell types
and conditions directly:

```python
# "INSR" is one of adata.var_names (see the example dataset)
loc.density_chart(adata,
                  main_variable="condition",
                  subtype_variable="cell_type",
                  numerical_variable="INSR")
```

### Personalising the colours

Colours can be customised for bar, waffle, polar, and density plots via
the `colors=` argument. Pass any sequence of hex strings or named
matplotlib colours. If you provide fewer colours than there are classes,
the palette is interpolated to fit; if you pass none, the default
`lotsOfCells` palette is used:

```python
loc.bar_chart(meta, main_variable="condition", subtype_variable="cell_type",
              sample_id="sample",
              colors=["#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072",
                      "#80B1D3", "#FDB462", "#B3DE69", "#FCCDE5"])

loc.waffle_chart(meta, main_variable="condition", subtype_variable="cell_type",
                 sample_id="sample",
                 colors=["#B3E2CD", "#FDCDAC", "#CBD5E8", "#F4CAE4",
                         "#E6F5C9", "#FFF2AE"])
```

### Polar plots

Polar plots are useful when you want to compare the raw number of cells
per class, for example to spot samples whose cell count is much larger or
smaller than the rest and that could disproportionately influence
downstream analyses:

```python
loc.polar_chart(meta, main_variable="condition",
                subtype_variable="cell_type", sample_id="sample")

loc.polar_chart(meta, main_variable="cell_type",
                subtype_variable="sample")
```

### Reproducibility

Every statistical function takes a `seed=` argument. Internally the
package uses `numpy.random.default_rng(seed)` so the same seed gives the
same numbers across runs and operating systems:

```python
results = loc.lots_of_cells(meta, main_variable="condition",
                            subtype_variable="cell_type",
                            sample_id="sample",
                            label_order=["mut", "wt"], seed=42)
```

### Differential proportion test — two conditions

The headline feature of `lotsOfCells` is the comparison of class proportions
between two conditions, with the **sample** (donor, patient, tissue section) as
the unit of replication. Define the two labels and the direction of the
contrast via `label_order` (the fold change is `label_order[0]` vs
`label_order[1]`) and the sample of each cell via `sample_id`. Every group
needs at least two samples.

```python
results = loc.lots_of_cells(
    sc_object=meta,
    main_variable="condition",
    subtype_variable="cell_type",
    sample_id="sample",
    label_order=["mut", "wt"],
    seed=0,
)
print(results)
```

**How the test works.** For each class k:

1. each sample s contributes its proportion p<sub>sk</sub> = c<sub>sk</sub> / n<sub>s</sub>
   (cells of class k / cells in the sample), with weight
   w<sub>s</sub> = √n<sub>s</sub>, capped at 2× the median weight, so larger
   samples count more, but sub-linearly;
2. each group's composition is the weighted mean
   m<sub>k</sub> = Σ w<sub>s</sub> p<sub>sk</sub> / Σ w<sub>s</sub>;
3. `groupFC` = log2((m<sub>k</sub><sup>A</sup> + ε) / (m<sub>k</sub><sup>B</sup> + ε)),
   where ε = ¼ / median(n<sub>s</sub>) is a quarter of a cell at the typical
   sample size. It keeps the ratio finite when a class is absent from a group
   and damps the fold change of very rare classes;
4. the null distribution is the same statistic after reshuffling the **sample
   labels** across the two groups: every relabelling when there are at most
   20,000, otherwise 20,000 random ones. The p-value is the share of
   relabellings at least as extreme as the observed one. With fewer than 12
   samples in total, the nulls of all classes are pooled instead (see
   [small cohorts](#small-cohorts));
5. the 95% CI resamples the samples within each group (1,000 bootstrap
   resamples).

The mean of c/n is the class proportion whatever the number of cells in a
sample, and ε is the same number for both groups. So groups that differ in
cells per sample (sequencing depth, tissue area) are compared without bias, also
for rare classes. `alternative="greater"` or `"less"` gives a one-sided test,
when the direction was specified beforehand.

**Unequal group sizes.** With equal cells per sample in both groups, any split
(6 vs 14, 50 vs 100, …) keeps the false-positive rate at 0.05. When the groups
differ both in size and in cells per sample, the test is no longer exact. In
the plasmode benchmark (6 vs 14, 20 vs 40 and 50 vs 100 donors, one group with
half the cells per sample), the rate for classes below 0.3% was 0.058–0.072
when the smaller group had fewer cells per sample, and 0.035–0.042 when the
larger group did. It did not grow with the number of samples.

A bubble plot of the fold changes is rendered alongside the result table. The
pink ribbon around each point shows the standard deviation of the permutation
null and the horizontal bar the 95% confidence interval of the observed fold
change.

The returned `pandas.DataFrame` has one row per class found in
`subtype_variable`:

| column                   | meaning                                                       |
| ------------------------ | ------------------------------------------------------------- |
| `groupFC`                | log2 fold change of the class proportion, `label_order[0]` vs `label_order[1]` |
| `percent_in_<label1>`    | proportion of this class in `label_order[0]` (weighted mean over samples) |
| `percent_in_<label2>`    | proportion of this class in `label_order[1]`                  |
| `p.adj`                  | Benjamini–Hochberg FDR-adjusted p-value                       |
| `sd.null`                | standard deviation of the permutation null of `groupFC`       |
| `CI95low`, `CI95high`    | 95% bootstrap confidence interval of `groupFC`                |
| `p.val`                  | raw p-value                                                   |

`results.attrs` holds the values shared by all rows: `p_min` (smallest
achievable p-value), `n_perms` (number of relabellings), `exact` (all
relabellings enumerated or not), `pooled_null` (null pooled across classes,
see below), `alternative` and `epsilon`. With
`verbose=True` the design is also printed.

If you only want the numerical results without the plot, pass
`plot=False`. You can also redraw the plot at any time:

```python
loc.plot_abundance_test(results, subtype_variable="cell_type",
                        pdf_file="abundance_test.pdf")
```

#### Small cohorts

The precision of a sample-level test comes from the number of samples, not
cells. Against a class's own permutation null, the smallest achievable p-value
is `1 / (number of relabellings)`, or twice that for a two-sided test with
equal group sizes, because swapping the two groups ties with the observed
split:

| design | relabellings | min p, own null (two-sided) |
|---|---|---|
| 3 vs 3 | 20 | 0.10 |
| 4 vs 4 | 70 | 0.029 |
| 3 vs 6 | 84 | 0.012 |
| 5 vs 5 | 252 | 0.008 |
| 4 vs 7 | 330 | 0.003 |
| 5 vs 6 | 462 | 0.002 |
| 6 vs 6 | 924 | 0.002 |

`p.adj` (Benjamini–Hochberg) multiplies the smallest p-value by the number of
classes, so with this floor it can hardly make a call in small cohorts (5 vs 5
with 20 types: 20 × 0.008 > 0.05). **With fewer than 12 samples in total,
`lots_of_cells` therefore pools the null across classes:** each
class's fold change and permutation null are divided by the SD of that null,
and its p-value is the share of all classes' standardised null values
(relabellings × classes) at least as extreme. The floor drops to
2 / (relabellings × classes), e.g. 0.005 at 3 vs 3 with 20 classes.
`results.attrs["pooled_null"]` is `True` when this was done, and `p_min` is the
pooled floor.

The pooled null is approximate: it assumes that the standardised nulls of the
classes have similar tails. In the plasmode benchmark (3 to 5 cohorts, 1,000
replicates per cohort and setting; unequal designs cut from balanced
replicates) it kept the false-positive rate at about 0.05 with equal cells per
sample in both groups, for 2 vs 2 to 5 vs 6 and 3 vs 8: 0.047–0.059 for types
below 0.3%, up to 0.066 for the most abundant. In balanced designs this held
also when one group had half the cells per sample. At 5 vs 5, BH found 1.7% of
2× changes (FDR 0.04) where each class's own null found 0.1%, about as many as
propeller, CLR + limma and crumblr; in unequal designs it found 0.8–2.6%
(own null: 0–1.4%). At 3 vs 3 a single class can now reach p < 0.05 (10% of 2×
changes), but BH still makes no calls; at 4 vs 4 it makes very few. From 12
samples on, each class's own exact null is used: at 6 vs 6 pooling gained a
little BH power but loosened calibration slightly, and at 7 vs 7 it gained
nothing.

**Caveat: unequal group sizes with unequal depth.** When the smaller group also
has fewer cells per sample (half, in the benchmark), the test is liberal for
rare classes: 0.06–0.09 at p < 0.05 for types below 0.3%, and BH made at least
one false call in 8–10% of studies with no true difference. Each class's own
null is mildly liberal there too (up to 0.07), so this is a limit of the
permutation test with unequal groups, which pooling amplifies. When the smaller
group has the deeper samples, the test is conservative.

A result at `p.val == results.attrs["p_min"]` is as strong as the cohort
allows. A one-sided `alternative` (when the direction was specified
beforehand) halves the floor for equal group sizes.

### Adjusting for covariates (two conditions)

When the two conditions also differ in something that changes composition —
age, sex, batch, site — pass those columns as `covariates`:

```python
# One age per sample, repeated on each of its cells
meta["age"] = meta["sample"].map({"A": 34, "B": 41, "C": 58, "D": 63, "E": 47, "F": 52})

results = loc.lots_of_cells(
    sc_object=meta,
    main_variable="condition",
    subtype_variable="cell_type",
    sample_id="sample",
    label_order=["mut", "wt"],
    covariates=["age"],
    seed=0,
)
```

Several columns can be given (`covariates=["age", "sex", "batch"]`), but each
one costs a degree of freedom: keep the number of model terms well below the
number of samples. The six samples of this toy example only show the call.

Each covariate must be constant within a sample and have no missing values.
Numeric columns enter linearly (standardised); other columns are categorical
(one indicator per level, the first level being the reference).

**How it works.**

1. LoC's statistic is the two-group case of a regression of the raw
   proportions, log(μ<sub>sk</sub> + ε) = β<sub>0</sub> + β·group<sub>s</sub> +
   γ·covariates<sub>s</sub>, with the same √n weights and ε (quasi-likelihood,
   variance μ + ε). Its estimating equations are linear in c/n, so the fit stays
   unbiased whatever the number of cells per sample, and without covariates it
   gives exactly LoC's `groupFC`. With covariates, `groupFC` = β / ln 2 is the
   adjusted log2 fold change.
2. Shuffling the sample labels would break the link between group and
   covariates, so the null is a **Freedman–Lane** permutation: the
   covariates-only model is fitted, its residuals are shuffled among the samples
   (20,000 times) and added back to each sample's fitted value, and a
   studentised score statistic of the group is recomputed. `p.adj` (BH) uses
   these p-values; the 95% CI refits the model on 1,000 bootstrap resamples of
   the samples within each group.
3. `percent_in_<label>` are standardised compositions: each group's predicted
   composition at every sample's own covariates, so `groupFC` is the log2 of
   their ratio (they need not sum exactly to one).

`results.attrs` adds `covariates` (the design columns used),
`r2_group_on_covariates` (how much of the group the covariates predict; near 1,
the data cannot separate them and power is low) and `method`.

**Calibration.** In a plasmode benchmark on OneK1K with the groups confounded
with age (18–22 years apart, 1,000 replicates per design), the unadjusted test
reached false-positive rates of 0.48–0.62 for age-associated cell types at 100
samples per group; adjusted for age, the rate stayed at 0.05–0.075 on average,
also when the older group had half the cells per sample.

**Limitations.** The test is approximate rather than exact: with fewer than 10
samples per group it was slightly liberal (about 0.06). A covariate whose
effect is curved needs a curved form — for example add `age2 = age**2` as a
second column, or bin it. Covariates are supported for two groups only.

### Symmetric Divergence Score — global dysregulation in class proportions

When you want to assess whether *the majority* of class proportions
change simultaneously between two conditions, use `entropy_score`. The
test computes a symmetric divergence score based on the Kullback–Leibler
(KL) divergence, then simulates a random distribution to estimate how
extreme the observed score is. Higher divergence scores suggest stronger
simultaneous changes across many classes.

```python
ent = loc.entropy_score(
    sc_object=meta,
    main_variable="condition",
    subtype_variable="cell_type",
    label_order=["mut", "wt"],
    sample_id="sample",
    seed=0,
)
print(ent)
```

The function returns a `pandas.Series` containing per-class relative
entropies plus the summary fields:

- `entropy_score` — observed symmetric divergence
- `p.val` — proportion of null scores that meet or exceed the observed
- `mean.random.entropy`, `sd.random.entropy` — summary of the null

With a `sample_id` (and at least two samples per group) the null reshuffles
**sample labels** between the groups, as in `lots_of_cells`
(`method="sample_permutation"`, the default then): every relabelling up to
20,000, otherwise 20,000 random ones. The result also reports `p.min` and
`n_perms`, and a bootstrap of the samples within each group gives `boot.sd`,
`boot.CI95low`, `boot.CI95high` and `boot.n` (`n_bootstrap=100` by default).
Without `sample_id`, or with `method="montecarlo"`, the original cell-level
Monte-Carlo null is used, with `permutations=` draws (e.g.
`permutations=10000`; slower).

### Single-class permutation test (one condition, sample-level)

`entropy_score` also supports a one-class mode that quantifies how
heterogeneous the samples are *within a single condition*. Pass
`label_order=["<single_condition>"]` and a `sample_id` column. The
function randomly partitions the samples into two halves, draws cells
from each sample's own composition, and measures the divergence between
the two halves; the distribution of those divergences tells you how much
real per-sample variability exists.

```python
result = loc.entropy_score(
    sc_object=meta,
    main_variable="condition",
    subtype_variable="cell_type",
    label_order=["mut"],
    sample_id="sample",
    permutations=1000,
    seed=0,
)
print(result)   # dict: cv, variation, relative_iqr, mean/sd/median.random.entropy
```

The reported coefficient of variation (`cv`) is classified in `variation` as
`Low` (≤35%), `Medium` (≤50%), or `High` (>50%).

### Differential proportion test — more than two conditions

With more than two groups in `label_order`, `lots_of_cells` tests for a
**trend along the order given**. Per class, it takes the same √n-weighted mean
proportion m_g of each group as the two-condition test, L_g = log2(m_g + ε), and
reports `trendFC`, the least-squares slope of L_g on the group position
0, 1, …, K−1, with every group counting equally. `trendFC` is a log2 fold change
per step along `label_order`: positive means the class increases across the
ordered conditions, negative that it decreases.

The slope is a weighted mean of the fold changes between neighbouring groups,
with more weight on the central steps (½ and ½ for 3 groups; 0.3, 0.4 and 0.3 for
4; 0.2, 0.3, 0.3 and 0.2 for 5). A single reversed step therefore weakens the
trend without hiding it. With 3 groups the slope is half the last-vs-first log2
fold change; the middle group's samples still enter the null. A class that
changes only in the middle groups has no trend; compare those groups with the
two-condition test instead.

The rest is as for two conditions: samples are the unit, the null relabels
samples across the ordered groups (every relabelling up to 20,000, otherwise
20,000 random ones), `p.adj` is Benjamini–Hochberg, and the 95% CI resamples
samples within groups. The null is not pooled across classes: three or more
groups give enough relabellings (1,680 for three groups of 3). The output has
`trendFC`, `percent_in_<group>` for every group, `p.adj`, `sd.null`,
`CI95low`, `CI95high` and `p.val`.

In the plasmode benchmark (3 and 4 ordered groups, 5–50 donors per group), the
false-positive rate stays at 0.05 also when the number of cells per donor falls
along the order, including for classes below 0.3%. The Goodman–Kruskal gamma
rank correlation used before reached 0.15–0.24 there with 50 donors per group.

```python
trend = loc.lots_of_cells(
    sc_object=meta,
    main_variable="times",
    subtype_variable="cell_type",
    sample_id="sample",
    label_order=["time 0h", "time 2h", "time 4h"],
    seed=0,
)
print(trend)

# Visualise the dynamics across the ordered groups
loc.dynamics_chart(trend)
```

`dynamics_chart` shows one line per class across the ordered groups in
the top panel, and `trendFC` with its 95% CI per class in the bottom panel.

### Cellular source of a gene's transcripts

`gene_source_score` asks which cell types a gene's transcripts come from, and
whether that changes between conditions. For each sample S and cell type C, the
contribution is the sum of the gene's expression in the cells of type C over
its sum in all cells of S. The contributions are compared between the groups
by relabelling samples, as in `lots_of_cells`: every relabelling when there
are at most `max_exact` (200,000), otherwise `permutations` random ones. With
two groups the effect is `diff`, the difference of the groups' mean
contributions; with more than two ordered groups it is `gammaCor`, a rank
correlation with the group order. Raw counts (`layer=` for an AnnData layer)
give the most interpretable contributions.

```python
gs = loc.gene_source_score(
    adata,
    gene="INSR",
    celltype_key="cell_type",
    sample_id="sample",
    main_variable="condition",
    label_order=["mut", "wt"],
    seed=0,
)
print(gs)

# One box per group and cell type, samples as points
loc.gene_source_boxplot(gs)
```

The result has one row per cell type: `mean_frac_<label>` for each group,
`diff` (or `gammaCor`), `p.val`, `p.adj` (Benjamini–Hochberg), `n_perms_used`
and `p.min`, the smallest achievable p-value (0.10 for a two-sided 3 vs 3).
With `plot=True` (the default) the contributions are also drawn as stacked
bars, one per sample (the figure of `gene_source_bar_chart`).

# Working with AnnData and spatial objects

Every function accepts an `AnnData` directly. The examples in this section read
your own files; replace the paths and column names with yours:

```python
import scanpy as sc

adata = sc.read_h5ad("my_dataset.h5ad")
loc.bar_chart(adata, main_variable="condition",
              subtype_variable="cell_type", sample_id="patient")
```

For `SpatialData`, pass the object as `sc_object`. If the object has more
than one table, use `table=` to pick the one whose `.obs` should be read:

```python
import spatialdata as sd

sdata = sd.read_zarr("my_visium_dataset.zarr")
loc.bar_chart(sdata, main_variable="region", subtype_variable="annotation",
              table="table")

loc.entropy_score(sdata, main_variable="region",
                  subtype_variable="annotation",
                  label_order=["tumor", "stroma"],
                  permutations=1000, seed=0,
                  table="table")
```

For `MuData`, pass the modality name as `table`:

```python
import mudata as md

mdata = md.read_h5mu("my_multiome.h5mu")
loc.lots_of_cells(mdata, main_variable="condition",
                  subtype_variable="cell_type", sample_id="donor",
                  label_order=["healthy", "disease"], seed=0,
                  table="rna")
```

# Saving plots to PDF

Every plotting function accepts a `pdf_file=` argument. When given, the
figure is saved with `bbox_inches="tight"` so that legends positioned
outside the axes are preserved:

```python
loc.bar_chart(meta, main_variable="condition", subtype_variable="cell_type",
              sample_id="sample", pdf_file="bar.pdf")

loc.waffle_chart(meta, main_variable="condition", subtype_variable="cell_type",
                 sample_id="sample", pdf_file="waffle.pdf")

loc.polar_chart(meta, main_variable="condition", subtype_variable="cell_type",
                sample_id="sample", pdf_file="polar.pdf")

loc.density_chart(meta, main_variable="condition", subtype_variable="cell_type",
                  numerical_variable="n_features_RNA", pdf_file="density.pdf")

# Plots auto-rendered by tests can also be saved
loc.lots_of_cells(meta, main_variable="condition", subtype_variable="cell_type",
                  sample_id="sample", label_order=["mut", "wt"],
                  seed=0, pdf_file="abundance.pdf")

loc.entropy_score(meta, main_variable="condition", subtype_variable="cell_type",
                  label_order=["mut", "wt"], sample_id="sample", seed=0,
                  pdf_file="entropy.pdf")

loc.dynamics_chart(trend, pdf_file="dynamics.pdf")

loc.gene_source_score(adata, gene="INSR", celltype_key="cell_type",
                      sample_id="sample", main_variable="condition",
                      label_order=["mut", "wt"], seed=0,
                      pdf_file="gene_source.pdf")
```

# API reference

| Function                | Purpose                                                          |
| ----------------------- | ---------------------------------------------------------------- |
| `lots_of_cells`         | Sample-level differential proportion test (2 labels, optionally adjusted for covariates) or trend test across ordered labels (>2) |
| `entropy_score`         | Symmetric divergence score for global proportion dysregulation; also 1-class permutation test |
| `bar_chart`             | Stacked barplot of proportions per group                         |
| `waffle_chart`          | Waffle plot (each tile = 1%)                                     |
| `polar_chart`           | Circular barplot of cell counts                                  |
| `density_chart`         | Ridge-style density plot of a numerical variable                 |
| `dynamics_chart`        | Per-class proportions across ordered groups with `trendFC` and CI |
| `plot_abundance_test`   | Bubble plot of `groupFC` ± SD of the permutation null, with 95% CI |
| `gene_source_score`     | Sample-level test of which cell types a gene's transcripts come from, between conditions |
| `gene_source_boxplot`   | Per-cell-type boxes of the transcript contributions, one per group |
| `gene_source_bar_chart` | Stacked bar per sample of the transcript contributions          |
| `get_metadata`          | Extract `.obs` from AnnData / SpatialData / MuData / DataFrame   |
| `get_palette`           | Return a list of colours, interpolating if necessary             |

# License

MIT.