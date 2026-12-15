# Presentation workspace

This is a clean starter workspace, separate from the existing code in
[`project_development/`](../project_development/). Its Python environment has
no Neutrions package or legacy project dependencies installed.

Activate the environment from the repository root:

```bash
source project_presentation/.venv/bin/activate
```

Raw input data is available under `data/raw/`. The raw files are hard-linked
to `project_development/data/raw/` to avoid duplicating their disk usage;
modifying a linked file's contents affects both workspaces. Processed data and
outputs for new presentation work belong in `data/processed/` and `outputs/`.

## Joint feature plots

`plot_joint_features` compares two chosen columns with scatter points, KDE
contours, and marginal histograms, grouped by a chosen column:

```python
from visualization import plot_joint_features

fig, axes = plot_joint_features(
    on_pairs, "E_1", "E_2", "is_ibd",
    row_col="dR", threshold_row=1.0,
    col_col="dt_shifted", threshold_col=[0, 500_000, 2_000_001],
)
```

Omit the threshold arguments for a single panel. Row thresholds split at
`<=` and `>`; column edges define half-open intervals `[low, high)`, so values
outside the edges are excluded from those panels. The default upper quantile
clips scatter and contours, while marginal histograms use the sampled panel
data within global bin ranges. Set `sample_size=None, quantile=1` to avoid
sampling and quantile clipping. Groups too small or singular for joint KDE
are still plotted as points, with a warning. The function returns a Matplotlib
figure and a two-dimensional array of joint axes.

## Background-subtracted pair-feature maps

`plot_pair_feature_excess` bins on-time and off-time pairs on the same two
feature axes, scales off-time counts by the number of off-time windows, and
plots the signed bin-by-bin excess:

```python
from visualization import plot_pair_feature_excess

ax = plot_pair_feature_excess(
    on_pairs,
    off_pairs.loc[off_pairs["false_ibd"] == 0],
    n_off_windows=10,
    x_col="E_1",
    y_col="E_2",
    bins=50,
)
```

Positive bins indicate an on-time excess; negative bins indicate more
exposure-normalized off-time candidates. This estimates excess over accidental
background only. The function returns the Matplotlib axes; use `ax.figure` to
save the plot.

## Selection diagnostics

`plot_selection_diagnostics` contains the reusable plots for comparing
classifier-selection efficiency, purity, prompt-energy spectra, selected
physics observables, and score distributions for near/far detectors. The
notebook remains responsible for model predictions and metric calculations;
pass those precomputed results to the plotting function:

```python
from visualization import plot_selection_diagnostics

figures = plot_selection_diagnostics(
    cache,
    on_pairs_near,
    off_pairs_near,
    on_pairs_far,
    off_pairs_far,
    n_off_windows=K,
    thresholds=cuts,
    e_bins=e_bins,
    e_centers=e_centers,
)
```

The function returns the five Matplotlib figures. Optional `col_e2`, `col_dt`,
and `col_dr` arguments override its automatic column detection for the
delayed-energy, coincidence-time, and prompt-delayed-distance panels.
