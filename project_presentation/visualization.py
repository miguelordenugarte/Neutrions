"""Plotting functions for the presentation project."""

import warnings

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure


_JOINT_STYLE = {
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.linewidth': 0.4,
    'grid.alpha': 0.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'legend.title_fontsize': 10,
    'lines.linewidth': 1.5,
    'lines.markersize': 4,
}

plt.rcParams.update(_JOINT_STYLE)


def plot_joint_features(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    group_col: str | None,
    *,
    row_col: str | None = None,
    threshold_row: float | None = None,
    col_col: str | None = None,
    threshold_col: list[float] | None = None,
    sample_size: int | None = 200_000,
    quantile: float = 0.9,
) -> tuple[Figure, np.ndarray]:
    """Plot one feature pair, optionally grouped and split into threshold panels.

    Row panels use <= and > threshold_row; column panels use consecutive
    half-open intervals in threshold_col. Sampling is per category (or across
    all rows when group_col is None). Scatter and joint KDE are clipped at
    global and per-category panel quantiles;
    marginal histograms use the sampled panel data with global bin ranges.
    Returns the figure and a 2-D array of joint axes.
    """
    if x_col == y_col:
        raise ValueError('x_col and y_col must be different.')
    if (row_col is None) != (threshold_row is None):
        raise ValueError('row_col and threshold_row must be provided together.')
    if (col_col is None) != (threshold_col is None):
        raise ValueError('col_col and threshold_col must be provided together.')
    if not 0 < quantile <= 1:
        raise ValueError('quantile must be in (0, 1].')
    if sample_size is not None and (
        not isinstance(sample_size, (int, np.integer)) or sample_size < 1
    ):
        raise ValueError('sample_size must be a positive integer or None.')
    if threshold_row is not None and not np.isfinite(threshold_row):
        raise ValueError('threshold_row must be finite.')
    if threshold_col is not None:
        edges = np.asarray(threshold_col, dtype=float)
        if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
            raise ValueError('threshold_col must contain at least two finite, increasing edges.')

    columns = list(dict.fromkeys(c for c in (x_col, y_col, group_col, row_col, col_col) if c is not None))
    missing = set(columns) - set(df.columns)
    if missing:
        raise KeyError(f'DataFrame is missing columns: {sorted(missing)}')
    data = df[columns].dropna().copy()
    if data.empty:
        raise ValueError('No rows have all required values.')
    plot_group_col = group_col
    if plot_group_col is None:
        plot_group_col = '__plot_group'
        while plot_group_col in data.columns:
            plot_group_col += '_'
        data[plot_group_col] = 'All data'

    numeric_cols = list(dict.fromkeys(c for c in (x_col, y_col, row_col, col_col) if c is not None))
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='raise')
        if not np.isfinite(data[col].to_numpy()).all():
            raise ValueError(f"Column '{col}' contains infinite values.")

    if sample_size is not None:
        data = pd.concat([
            group.sample(n=min(len(group), sample_size), random_state=42)
            for _, group in data.groupby(plot_group_col, sort=False, observed=True)
        ])
    categories = list(pd.unique(data[plot_group_col]))
    colours = sns.color_palette('pastel', n_colors=len(categories))
    palette = dict(zip(categories, colours))
    marker_shapes = ['o', 's', '^', 'D', 'v', 'P']
    markers = {cat: marker_shapes[i % len(marker_shapes)] for i, cat in enumerate(categories)}
    x_min, x_lim = data[x_col].min(), data[x_col].quantile(quantile)
    y_min, y_lim = data[y_col].min(), data[y_col].quantile(quantile)

    rows = [(None, 'All Data')] if row_col is None else [
        (data[row_col] <= threshold_row, f'{row_col} ≤ {threshold_row}'),
        (data[row_col] > threshold_row, f'{row_col} > {threshold_row}'),
    ]
    cols = [(None, '')] if col_col is None else [
        ((data[col_col] >= lo) & (data[col_col] < hi), f'{lo:g} ≤ {col_col} < {hi:g}')
        for lo, hi in zip(edges[:-1], edges[1:])
    ]

    with plt.rc_context(_JOINT_STYLE):
        fig = plt.figure(figsize=(15 * len(cols), 15 * len(rows)), layout='constrained')
        grid = fig.add_gridspec(len(rows), len(cols))
        axes = np.empty((len(rows), len(cols)), dtype=object)
        for i, (row_mask, row_title) in enumerate(rows):
            for j, (col_mask, col_title) in enumerate(cols):
                mask = pd.Series(True, index=data.index)
                if row_mask is not None:
                    mask &= row_mask
                if col_mask is not None:
                    mask &= col_mask
                subset = data.loc[mask]
                panel = grid[i, j].subgridspec(4, 4, wspace=0.05, hspace=0.05)
                ax = fig.add_subplot(panel[1:, :3])
                ax_x = fig.add_subplot(panel[0, :3], sharex=ax)
                ax_y = fig.add_subplot(panel[1:, 3], sharey=ax)
                axes[i, j] = ax
                ax_x.tick_params(axis='both', labelbottom=False, labelleft=False, bottom=False, left=False)
                ax_y.tick_params(axis='both', labelbottom=False, labelleft=False, bottom=False, left=False)
                ax_x.set_title(f'{row_title}  {col_title}'.strip(), fontsize=10)
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                if subset.empty:
                    ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                    continue

                cuts = subset.groupby(plot_group_col, observed=True)[[x_col, y_col]].transform(
                    lambda values: values.quantile(quantile)
                )
                scatter = subset[
                    (subset[x_col] <= cuts[x_col]) & (subset[y_col] <= cuts[y_col])
                    & (subset[x_col] <= x_lim) & (subset[y_col] <= y_lim)
                ]
                if scatter.empty:
                    warnings.warn(
                        f'No points remain after quantile clipping in {row_title} {col_title}.',
                        UserWarning,
                        stacklevel=2,
                    )
                if not scatter.empty:
                    sns.scatterplot(
                        data=scatter, x=x_col, y=y_col, hue=plot_group_col, style=plot_group_col,
                        palette=palette, markers=markers, ax=ax, alpha=0.4, s=15, linewidth=0,
                    )
                    kde_groups = []
                    skipped = []
                    for category, group in scatter.groupby(plot_group_col, sort=False, observed=True):
                        points = group[[x_col, y_col]].to_numpy(dtype=float)
                        if len(points) < 3 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
                            skipped.append(category)
                        else:
                            kde_groups.append(group)
                    if skipped:
                        warnings.warn(
                            f'Joint KDE omitted for singular or small groups in {row_title} {col_title}: {skipped}',
                            UserWarning,
                            stacklevel=2,
                        )
                    if kde_groups:
                        sns.kdeplot(
                            data=pd.concat(kde_groups), x=x_col, y=y_col,
                            hue=plot_group_col, palette=palette,
                            ax=ax, levels=[0.1, 0.25, 0.5, 0.75, 0.9], alpha=0.8, legend=False,
                        )
                    if group_col is None:
                        ax.get_legend().remove()
                    else:
                        sns.move_legend(
                            ax, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0,
                            title=group_col, framealpha=0.9, edgecolor='0.7',
                        )
                sns.histplot(
                    data=subset, x=x_col, hue=plot_group_col, ax=ax_x, palette=palette,
                    element='step', fill=False, linewidth=2,
                    binrange=(x_min, x_lim) if x_min < x_lim else None,
                    kde=subset[x_col].nunique() > 1, legend=False,
                )
                sns.histplot(
                    data=subset, y=y_col, hue=plot_group_col, ax=ax_y, palette=palette,
                    element='step', fill=False, linewidth=2,
                    binrange=(y_min, y_lim) if y_min < y_lim else None,
                    kde=subset[y_col].nunique() > 1, legend=False,
                )
                ax_x.set(xlabel='', ylabel='')
                ax_y.set(xlabel='', ylabel='')
        return fig, axes


def plot_energy_distribution(
    df: pd.DataFrame,
    *,
    bins: int = 100,
    ax: Axes | None = None,
) -> Axes:
    """Plot raw event energies by label, with a logarithmic count axis."""
    if 'energy' not in df.columns:
        raise KeyError("DataFrame must contain an 'energy' column.")
    if 'label_name' not in df.columns:
        raise KeyError("DataFrame must contain a 'label_name' column.")
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError('bins must be a positive integer.')

    plot_data = df[['energy', 'label_name']].copy()
    plot_data['energy'] = pd.to_numeric(plot_data['energy'], errors='raise')
    plot_data = plot_data.dropna(subset=['energy', 'label_name'])
    if plot_data.empty:
        raise ValueError("No rows have both energy and label_name values to plot.")
    energy = plot_data['energy'].to_numpy()
    if not np.isfinite(energy).all():
        raise ValueError("The 'energy' column contains infinite values.")

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        data=plot_data,
        x='energy',
        hue='label_name',
        bins=bins,
        element='step',
        fill=False,
        ax=ax,
    )
    ax.set_yscale('log')
    ax.set_title('Raw Event Energy Distribution by Label')
    ax.set_xlabel('Energy')
    ax.set_ylabel('Number of events (log scale)')
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title('Label')
    ax.figure.tight_layout()
    plt.show()
    return ax


def plot_pair_energy_distribution(
    on_pairs: pd.DataFrame,
    off_pairs: pd.DataFrame,
    *,
    n_off_windows: int,
    bins: int = 100,
    axes: tuple[Axes, Axes] | None = None,
) -> tuple[Axes, Axes]:
    """Compare E_2 distributions and show the off-time-subtracted excess.

    The off-time histogram is scaled by ``n_off_windows`` to match one
    on-time window. The residual error bars use an independent-Poisson
    approximation; candidate pairs can share events, so treat them cautiously.
    """
    required_columns = {'E_2'}
    for name, pairs in (('on_pairs', on_pairs), ('off_pairs', off_pairs)):
        missing = required_columns.difference(pairs.columns)
        if missing:
            raise KeyError(f"{name} is missing required columns: {sorted(missing)}")
    if not isinstance(n_off_windows, (int, np.integer)) or n_off_windows < 1:
        raise ValueError('n_off_windows must be a positive integer.')
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError('bins must be a positive integer.')

    on_energy = pd.to_numeric(on_pairs['E_2'], errors='raise').dropna().to_numpy(dtype=float)
    off_energy = pd.to_numeric(off_pairs['E_2'], errors='raise').dropna().to_numpy(dtype=float)
    if on_energy.size + off_energy.size == 0:
        raise ValueError('No pair energies are available to plot.')
    if not np.isfinite(on_energy).all() or not np.isfinite(off_energy).all():
        raise ValueError('Pair energies contain infinite values.')

    all_energy = np.concatenate((on_energy, off_energy))
    bin_edges = np.histogram_bin_edges(all_energy, bins=bins)
    on_counts, _ = np.histogram(on_energy, bins=bin_edges)
    off_counts_raw, _ = np.histogram(off_energy, bins=bin_edges)
    off_counts = off_counts_raw / n_off_windows
    excess = on_counts - off_counts
    excess_uncertainty = np.sqrt(on_counts + off_counts_raw / n_off_windows**2)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    if axes is None:
        _, (ax_counts, ax_excess) = plt.subplots(
            2,
            1,
            figsize=(10, 8),
            sharex=True,
            gridspec_kw={'height_ratios': [2, 1]},
        )
    else:
        ax_counts, ax_excess = axes

    ax_counts.stairs(
        on_counts,
        bin_edges,
        color='magenta',
        linewidth=2,
        label='On-time candidates',
    )
    ax_counts.stairs(
        off_counts,
        bin_edges,
        color='black',
        linewidth=1.5,
        label=f'Off-time background / {n_off_windows}',
    )
    ax_counts.set_yscale('log')
    ax_counts.set_ylim(bottom=0.5 / n_off_windows)
    ax_counts.set_title('E_2 Energy: On-time and Exposure-Normalized Off-time')
    ax_counts.set_ylabel('Pair counts per bin (log scale)')
    ax_counts.legend()
    ax_counts.grid(True, which='both', alpha=0.2)

    ax_excess.axhline(0, color='black', linewidth=1, linestyle=':')
    ax_excess.errorbar(
        bin_centers,
        excess,
        yerr=excess_uncertainty,
        fmt='o-',
        markersize=3,
        linewidth=1,
        color='royalblue',
        label='On-time − normalized off-time',
    )
    ax_excess.set_xlabel('E_2 Energy')
    ax_excess.set_ylabel('Count excess')
    ax_excess.legend()
    ax_excess.grid(True, alpha=0.2)

    ax_counts.figure.tight_layout()
    plt.show()
    return ax_counts, ax_excess


def plot_pair_feature_excess(
    on_pairs: pd.DataFrame,
    off_pairs: pd.DataFrame,
    *,
    n_off_windows: int,
    x_col: str = 'E_1',
    y_col: str = 'E_2',
    bins: int = 50,
    ax: Axes | None = None,
) -> Axes:
    """Plot the 2D on-time excess over exposure-normalized off-time pairs."""
    required_columns = {x_col, y_col}
    for name, pairs in (('on_pairs', on_pairs), ('off_pairs', off_pairs)):
        missing = required_columns.difference(pairs.columns)
        if missing:
            raise KeyError(f"{name} is missing required columns: {sorted(missing)}")
    if not isinstance(n_off_windows, (int, np.integer)) or n_off_windows < 1:
        raise ValueError('n_off_windows must be a positive integer.')
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError('bins must be a positive integer.')

    def get_points(pairs: pd.DataFrame) -> np.ndarray:
        values = pairs[[x_col, y_col]].apply(pd.to_numeric, errors='raise').dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{x_col!r} and {y_col!r} must contain only finite values.")
        return values

    on_points = get_points(on_pairs)
    off_points = get_points(off_pairs)
    if on_points.size + off_points.size == 0:
        raise ValueError('No pair values are available to plot.')

    all_points = np.concatenate((on_points, off_points), axis=0)
    x_edges = np.histogram_bin_edges(all_points[:, 0], bins=bins)
    y_edges = np.histogram_bin_edges(all_points[:, 1], bins=bins)
    on_counts, _, _ = np.histogram2d(
        on_points[:, 0], on_points[:, 1], bins=(x_edges, y_edges)
    )
    off_counts_raw, _, _ = np.histogram2d(
        off_points[:, 0], off_points[:, 1], bins=(x_edges, y_edges)
    )

    excess = on_counts - off_counts_raw / n_off_windows
    limit = float(np.max(np.abs(excess)))
    if limit == 0:
        limit = 1.0
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    mesh = ax.pcolormesh(
        x_edges, y_edges, excess.T, cmap='RdBu_r', norm=norm, shading='auto'
    )
    ax.figure.colorbar(
        mesh, ax=ax, label='On-time − normalized off-time counts'
    )
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f'Background-subtracted {x_col} vs {y_col}')
    ax.figure.tight_layout()
    plt.show()
    return ax


def plot_coincidence_time(df, unit_conversion=1000):
    """
    Plots the IBD coincidence time distribution in physical units (us).
    Default unit_conversion=1000 input is in ns.
    """
    prompt = df[df['label'] == 1][['pair_id', 'time']].rename(columns={'time': 't_p'})
    delayed = df[df['label'] == 2][['pair_id', 'time']].rename(columns={'time': 't_d'})
    coincidence_df = pd.merge(prompt, delayed, on='pair_id')
    
    coincidence_df['delta_t_us'] = (coincidence_df['t_d'] - coincidence_df['t_p']) / unit_conversion
    tau_measured = round(coincidence_df['delta_t_us'].mean(), 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    sns.histplot(
        data=coincidence_df, x='delta_t_us', bins=100, 
        stat="density", element="step", color="navy", alpha=0.3, ax=ax1
    )

    t_range = np.linspace(0, coincidence_df['delta_t_us'].max(), 500)
    ax1.plot(t_range, (1/tau_measured) * np.exp(-t_range/tau_measured), 
             color='crimson', lw=2, label=f'Fit: $\\tau$ = {tau_measured:.2f} $\\mu$s')
    
    ax1.set_title('Linear Scale: PDF of Neutron Capture', fontsize=13)
    ax1.set_xlabel(r'$\Delta t$ [$\mu$s]')
    ax1.set_ylabel('Probability Density')
    ax1.legend()

    sns.histplot(
        data=coincidence_df, x='delta_t_us', bins=100, 
        stat="count", element="step", color="navy", alpha=0.3, log_scale=(False, True), ax=ax2
    )
    ax2.set_title('Log Scale: Linearity Check (Stochastic Process)', fontsize=13)
    ax2.set_xlabel(r'$\Delta t$ [$\mu$s]')
    ax2.set_ylabel('Log(Counts)')
    
    ax2.axvline(tau_measured, color='crimson', linestyle='--', alpha=0.7, 
                label=f'Mean Time ($\\tau$)')
    ax2.legend()

    plt.suptitle('IBD Coincidence Time Analysis: Thermal Neutron Capture', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()
    
    return tau_measured


def _resolve_diagnostic_column(
    df: pd.DataFrame,
    candidates: list[str],
    manual: str | None = None,
) -> str | None:
    if manual is not None:
        return manual if manual in df.columns else None
    return next((column for column in candidates if column in df.columns), None)


def _normalized_subtracted_histogram(
    values_on: np.ndarray | pd.Series,
    values_off: np.ndarray | pd.Series,
    bins: np.ndarray,
    n_off_windows: int,
) -> tuple[np.ndarray, np.ndarray]:
    on_counts, _ = np.histogram(values_on, bins=bins)
    off_counts, _ = np.histogram(values_off, bins=bins)
    signal = on_counts - off_counts / n_off_windows
    uncertainty = np.sqrt(on_counts + off_counts / n_off_windows**2)
    area = float(np.sum(signal * np.diff(bins)))
    if area <= 0:
        return (
            np.full_like(signal, np.nan, dtype=float),
            np.full_like(uncertainty, np.nan, dtype=float),
        )
    return signal / area, uncertainty / area


def _binned_selection_efficiency_purity(
    df_on: pd.DataFrame,
    df_off: pd.DataFrame,
    probs_on: np.ndarray,
    probs_off: np.ndarray,
    threshold: float,
    bins: np.ndarray,
    n_off_windows: int,
) -> dict[str, np.ndarray]:
    selected_on = probs_on >= threshold
    selected_off = probs_off >= threshold
    h_on_pass, _ = np.histogram(df_on.loc[selected_on, "E_1"], bins=bins)
    h_off_pass, _ = np.histogram(df_off.loc[selected_off, "E_1"], bins=bins)
    h_on_fail, _ = np.histogram(df_on.loc[~selected_on, "E_1"], bins=bins)
    h_off_fail, _ = np.histogram(df_off.loc[~selected_off, "E_1"], bins=bins)

    signal_pass = h_on_pass - h_off_pass / n_off_windows
    signal_fail = h_on_fail - h_off_fail / n_off_windows
    signal_total = signal_pass + signal_fail
    variance_pass = h_on_pass + h_off_pass / n_off_windows**2
    variance_fail = h_on_fail + h_off_fail / n_off_windows**2

    valid = (signal_pass >= 25.0) & (signal_total >= 25.0)
    efficiency = np.where(valid, signal_pass / np.maximum(signal_total, 1.0), np.nan)
    efficiency_error = np.where(
        valid,
        np.sqrt((1.0 - efficiency) ** 2 * variance_pass + efficiency**2 * variance_fail)
        / np.maximum(signal_total, 1.0),
        np.nan,
    )
    purity = np.where(valid, signal_pass / np.maximum(h_on_pass, 1.0), np.nan)
    purity_error = np.where(
        valid,
        np.sqrt(
            (1.0 - purity) ** 2 / np.maximum(h_on_pass, 1.0)
            + h_off_pass / (n_off_windows**2 * np.maximum(h_on_pass, 1.0) ** 2)
        ),
        np.nan,
    )
    return {
        "ok": valid,
        "eff": efficiency,
        "eff_err": efficiency_error,
        "pur": purity,
        "pur_err": purity_error,
    }


def plot_selection_diagnostics(
    cache: list[dict],
    on_pairs_near: pd.DataFrame,
    off_pairs_near: pd.DataFrame,
    on_pairs_far: pd.DataFrame,
    off_pairs_far: pd.DataFrame,
    *,
    n_off_windows: int,
    thresholds: np.ndarray,
    e_bins: np.ndarray,
    e_centers: np.ndarray,
    col_e2: str | None = None,
    col_dt: str | None = None,
    col_dr: str | None = None,
) -> tuple[Figure, ...]:
    """Plot threshold, energy, score, and selected-observable diagnostics.

    ``cache`` contains the model scores and precomputed scan/bin metrics built
    in the notebook. The function owns only the reusable plotting logic.
    """
    if not cache:
        raise ValueError("cache must contain at least one model's diagnostics.")
    if len(cache) > 2:
        raise ValueError("At most two models are supported by the current plot styles.")
    if not isinstance(n_off_windows, (int, np.integer)) or n_off_windows < 1:
        raise ValueError("n_off_windows must be a positive integer.")
    if e_bins.ndim != 1 or len(e_bins) < 2 or np.any(np.diff(e_bins) <= 0):
        raise ValueError("e_bins must contain at least two increasing edges.")
    if len(e_centers) != len(e_bins) - 1:
        raise ValueError("e_centers must contain one value for each energy bin.")
    if thresholds.ndim != 1 or len(thresholds) == 0:
        raise ValueError("thresholds must be a non-empty one-dimensional array.")

    figures: list[Figure] = []
    cuts = thresholds

    fig, axes = plt.subplots(
        len(cache), 2, figsize=(12.5, 4.3 * len(cache)), sharex=True, sharey="col"
    )
    axes = np.atleast_2d(axes)
    for row, diagnostic in enumerate(cache):
        ax1, ax2 = axes[row]
        near, far = diagnostic["scan_n"], diagnostic["scan_f"]
        threshold, tag = diagnostic["thr"], diagnostic["tag"]

        ax1.plot(cuts, near["eff"], color="tab:blue", lw=2.0, label="Near (data-driven)")
        ax1.fill_between(
            cuts, near["eff"] - near["eff_err"], near["eff"] + near["eff_err"],
            color="tab:blue", alpha=0.2,
        )
        ax1.plot(cuts, far["eff"], color="tab:red", lw=2.0, linestyle="--", label="Far (data-driven)")
        ax1.fill_between(
            cuts, far["eff"] - far["eff_err"], far["eff"] + far["eff_err"],
            color="tab:red", alpha=0.2,
        )
        ax1.axvline(threshold, color="black", linestyle=":", lw=1.4, label=rf"$T^* = {threshold:.4f}$")
        ax1.set_ylabel(r"Signal Efficiency $\varepsilon(T)$")
        ax1.set_title(f"{tag}: Selection Efficiency (Near vs. Far)")
        ax1.set_ylim(0.5, 1.05)
        ax1.legend()
        ax1.grid(alpha=0.3)

        near_ok = near["n_on"] >= 50
        far_ok = far["n_on"] >= 50
        ax2.plot(cuts[near_ok], near["pur"][near_ok], color="tab:blue", lw=2.0, label="Near Purity")
        ax2.fill_between(
            cuts[near_ok], near["pur"][near_ok] - near["pur_err"][near_ok],
            np.minimum(1.0, near["pur"][near_ok] + near["pur_err"][near_ok]),
            color="tab:blue", alpha=0.2,
        )
        ax2.plot(
            cuts[far_ok], far["pur"][far_ok], color="tab:red", lw=2.0,
            linestyle="--", label="Far Purity",
        )
        ax2.fill_between(
            cuts[far_ok], far["pur"][far_ok] - far["pur_err"][far_ok],
            np.minimum(1.0, far["pur"][far_ok] + far["pur_err"][far_ok]),
            color="tab:red", alpha=0.2,
        )
        ax2.axvline(threshold, color="black", linestyle=":", lw=1.4, label=rf"$T^* = {threshold:.4f}$")
        ax2.set_ylabel(r"Sample Purity $S(T) / N_{\mathrm{on}}(T)$")
        ax2.set_title(f"{tag}: Detector-Specific Purity vs. Threshold")
        ax2.set_ylim(0.0, 1.05)
        ax2.legend()
        ax2.grid(alpha=0.3)

    axes[-1, 0].set_xlabel(r"Raw Classifier Score Threshold $T$")
    axes[-1, 1].set_xlabel(r"Raw Classifier Score Threshold $T$")
    fig.tight_layout()
    plt.show()
    figures.append(fig)

    fig, axes = plt.subplots(
        len(cache), 2, figsize=(12.5, 4.3 * len(cache)), sharex=True, sharey="col"
    )
    axes = np.atleast_2d(axes)
    for row, diagnostic in enumerate(cache):
        ax1, ax2 = axes[row]
        near = _binned_selection_efficiency_purity(
            on_pairs_near,
            off_pairs_near,
            diagnostic["p_on_n"],
            diagnostic["p_off_n"],
            diagnostic["thr"],
            e_bins,
            n_off_windows,
        )
        far = _binned_selection_efficiency_purity(
            on_pairs_far,
            off_pairs_far,
            diagnostic["p_on_f"],
            diagnostic["p_off_f"],
            diagnostic["thr"],
            e_bins,
            n_off_windows,
        )
        threshold, tag = diagnostic["thr"], diagnostic["tag"]

        ax1.errorbar(
            e_centers[near["ok"]] - 0.03, near["eff"][near["ok"]],
            yerr=near["eff_err"][near["ok"]], fmt="o", color="tab:blue",
            ms=4.5, label="Near",
        )
        ax1.errorbar(
            e_centers[far["ok"]] + 0.03, far["eff"][far["ok"]],
            yerr=far["eff_err"][far["ok"]], fmt="s", color="tab:red",
            ms=4.2, alpha=0.85, label="Far",
        )
        ax1.axhline(diagnostic["eff_n_thr"], color="tab:blue", linestyle=":", lw=1.2, alpha=0.7)
        ax1.set_ylabel(r"Signal Efficiency $\varepsilon(E_1)$")
        ax1.set_title(f"{tag}: Efficiency vs. Prompt Energy ($T^* = {threshold:.4f}$)")
        ax1.set_ylim(0.70, 1.10)
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.errorbar(
            e_centers[near["ok"]] - 0.03, near["pur"][near["ok"]],
            yerr=near["pur_err"][near["ok"]], fmt="o", color="tab:blue",
            ms=4.5, label="Near Purity",
        )
        ax2.errorbar(
            e_centers[far["ok"]] + 0.03, far["pur"][far["ok"]],
            yerr=far["pur_err"][far["ok"]], fmt="s", color="tab:red",
            ms=4.2, alpha=0.85, label="Far Purity",
        )
        ax2.axvline(3.0, color="gray", linestyle="--", lw=1.1, label="Radioactivity edge (~3 MeV)")
        ax2.set_ylabel("Purity per Energy Bin")
        ax2.set_title(f"{tag}: Purity vs. Prompt Energy ($T^* = {threshold:.4f}$)")
        ax2.set_ylim(0.50, 1.05)
        ax2.legend()
        ax2.grid(alpha=0.3)

    axes[-1, 0].set_xlabel(r"Prompt Energy $E_1$ [MeV]")
    axes[-1, 1].set_xlabel(r"Prompt Energy $E_1$ [MeV]")
    fig.tight_layout()
    plt.show()
    figures.append(fig)

    fine_bins = np.linspace(0.7, 9.5, 89)
    fine_centers = 0.5 * (fine_bins[:-1] + fine_bins[1:])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharex=True, sharey=True)
    model_styles = [("tab:blue", "-", 1.8), ("tab:orange", "--", 1.8)]
    far_styles = [("tab:red", "-", 1.8), ("tab:purple", "--", 1.8)]
    detector_panels = [
        (axes[0], "Near Detector", on_pairs_near, off_pairs_near, "p_on_n", "p_off_n", model_styles),
        (axes[1], "Far Detector", on_pairs_far, off_pairs_far, "p_on_f", "p_off_f", far_styles),
    ]
    for ax, title, df_on, df_off, key_on, key_off, styles in detector_panels:
        h_raw, _ = np.histogram(df_on["E_1"], bins=fine_bins)
        h_acc, _ = np.histogram(df_off["E_1"], bins=fine_bins)
        ax.step(
            fine_centers, np.maximum(h_raw, 0.5), where="mid", color="black",
            lw=1.4, label="All on-time pairs",
        )
        ax.step(
            fine_centers, np.maximum(h_acc / n_off_windows, 0.5), where="mid",
            color="gray", lw=1.2, linestyle=":", label="All accidentals (off / K)",
        )
        for diagnostic, (color, linestyle, linewidth) in zip(cache, styles):
            selected_on = diagnostic[key_on] >= diagnostic["thr"]
            selected_off = diagnostic[key_off] >= diagnostic["thr"]
            h_on, _ = np.histogram(df_on.loc[selected_on, "E_1"], bins=fine_bins)
            h_off, _ = np.histogram(df_off.loc[selected_off, "E_1"], bins=fine_bins)
            h_signal = h_on - h_off / n_off_windows
            positive = h_signal > 0
            ax.step(
                fine_centers[positive], h_signal[positive], where="mid",
                color=color, linestyle=linestyle, lw=linewidth,
                label=f"{diagnostic['tag']} IBDs ($T^*={diagnostic['thr']:.3f}$)",
            )
        ax.set_yscale("log")
        ax.set_ylim(1.0, None)
        ax.set_xlabel(r"Prompt Energy $E_1$ [MeV]")
        ax.set_title(f"{title}: Before vs. After Selection (A & B)")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("Counts / 0.1 MeV (log scale)")
    fig.tight_layout()
    plt.show()
    figures.append(fig)

    e2_col = _resolve_diagnostic_column(
        on_pairs_near, ["E_2", "E2", "Ed", "E_d", "E_delayed"], col_e2
    )
    dt_col = _resolve_diagnostic_column(
        on_pairs_near, ["dt", "delta_t", "dt_us", "dt_ns", "d_t", "time_diff"], col_dt
    )
    dr_col = _resolve_diagnostic_column(
        on_pairs_near, ["dr", "delta_r", "dist", "distance", "d_r", "r_diff"], col_dr
    )
    print(f"Matched physics columns -> E2: {e2_col} | dt: {dt_col} | dr: {dr_col}")

    observable_styles = [
        ("tab:blue", "o", "tab:red", "s"),
        ("tab:cyan", "^", "tab:orange", "D"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    ax = axes[0]
    if e2_col is not None:
        bins_e2 = np.linspace(1.4, 3.0, 41)
        centers_e2 = 0.5 * (bins_e2[:-1] + bins_e2[1:])
        for diagnostic, (color_near, marker_near, color_far, marker_far) in zip(cache, observable_styles):
            selected_near_on = diagnostic["p_on_n"] >= diagnostic["thr"]
            selected_near_off = diagnostic["p_off_n"] >= diagnostic["thr"]
            selected_far_on = diagnostic["p_on_f"] >= diagnostic["thr"]
            selected_far_off = diagnostic["p_off_f"] >= diagnostic["thr"]
            density_near, error_near = _normalized_subtracted_histogram(
                on_pairs_near.loc[selected_near_on, e2_col],
                off_pairs_near.loc[selected_near_off, e2_col],
                bins_e2, n_off_windows,
            )
            density_far, error_far = _normalized_subtracted_histogram(
                on_pairs_far.loc[selected_far_on, e2_col],
                off_pairs_far.loc[selected_far_off, e2_col],
                bins_e2, n_off_windows,
            )
            ax.errorbar(
                centers_e2, density_near, yerr=error_near, fmt=marker_near,
                ms=3.2, color=color_near, alpha=0.85, label=f"{diagnostic['tag']} Near",
            )
            ax.errorbar(
                centers_e2, density_far, yerr=error_far, fmt=marker_far,
                ms=3.2, color=color_far, alpha=0.75, label=f"{diagnostic['tag']} Far",
            )
        ax.axvline(2.22, color="black", linestyle=":", lw=1.1, label="$n$H (2.22 MeV)")
        ax.set_xlabel(f"Delayed Energy ({e2_col}) [MeV]")
        ax.set_ylabel("Normalized Density [1 / MeV]")
        ax.set_title("Delayed Energy After Subtraction")
        ax.legend(fontsize=7.8)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Set COL_E2 to delayed-energy column", ha="center", va="center")

    ax = axes[1]
    if dt_col is not None:
        selected = cache[0]["p_on_n"] >= cache[0]["thr"]
        median_dt = float(np.nanmedian(on_pairs_near.loc[selected, dt_col]))
        scale_dt = 1e-3 if median_dt > 5e3 else (1e6 if median_dt < 1e-2 else 1.0)
        bins_dt = np.linspace(0.0, 1500.0, 38)
        centers_dt = 0.5 * (bins_dt[:-1] + bins_dt[1:])
        for diagnostic, (color_near, marker_near, color_far, marker_far) in zip(cache, observable_styles):
            selected_near_on = diagnostic["p_on_n"] >= diagnostic["thr"]
            selected_near_off = diagnostic["p_off_n"] >= diagnostic["thr"]
            selected_far_on = diagnostic["p_on_f"] >= diagnostic["thr"]
            selected_far_off = diagnostic["p_off_f"] >= diagnostic["thr"]
            density_near, error_near = _normalized_subtracted_histogram(
                on_pairs_near.loc[selected_near_on, dt_col].to_numpy(float) * scale_dt,
                off_pairs_near.loc[selected_near_off, dt_col].to_numpy(float) * scale_dt,
                bins_dt, n_off_windows,
            )
            density_far, error_far = _normalized_subtracted_histogram(
                on_pairs_far.loc[selected_far_on, dt_col].to_numpy(float) * scale_dt,
                off_pairs_far.loc[selected_far_off, dt_col].to_numpy(float) * scale_dt,
                bins_dt, n_off_windows,
            )
            positive_near, positive_far = density_near > 0, density_far > 0
            ax.errorbar(
                centers_dt[positive_near], density_near[positive_near],
                yerr=error_near[positive_near], fmt=marker_near, ms=3.2,
                color=color_near, alpha=0.85, label=f"{diagnostic['tag']} Near",
            )
            ax.errorbar(
                centers_dt[positive_far], density_far[positive_far],
                yerr=error_far[positive_far], fmt=marker_far, ms=3.2,
                color=color_far, alpha=0.75, label=f"{diagnostic['tag']} Far",
            )
        ax.set_yscale("log")
        ax.set_xlabel(r"Coincidence Time $\Delta t$ [$\mu$s]")
        ax.set_ylabel(r"Normalized Density [1 / $\mu$s]")
        ax.set_title(r"Coincidence Time ($\tau \approx 200\ \mu$s)")
        ax.legend(fontsize=7.8)
        ax.grid(alpha=0.3, which="both")
    else:
        ax.text(0.5, 0.5, "Set COL_DT to coincidence-time column", ha="center", va="center")

    ax = axes[2]
    if dr_col is not None:
        selected = cache[0]["p_on_n"] >= cache[0]["thr"]
        high_dr = float(np.nanpercentile(on_pairs_near.loc[selected, dr_col], 99.5))
        bins_dr = np.linspace(0.0, high_dr, 40)
        centers_dr = 0.5 * (bins_dr[:-1] + bins_dr[1:])
        for diagnostic, (color_near, marker_near, color_far, marker_far) in zip(cache, observable_styles):
            selected_near_on = diagnostic["p_on_n"] >= diagnostic["thr"]
            selected_near_off = diagnostic["p_off_n"] >= diagnostic["thr"]
            selected_far_on = diagnostic["p_on_f"] >= diagnostic["thr"]
            selected_far_off = diagnostic["p_off_f"] >= diagnostic["thr"]
            density_near, error_near = _normalized_subtracted_histogram(
                on_pairs_near.loc[selected_near_on, dr_col].to_numpy(float),
                off_pairs_near.loc[selected_near_off, dr_col].to_numpy(float),
                bins_dr, n_off_windows,
            )
            density_far, error_far = _normalized_subtracted_histogram(
                on_pairs_far.loc[selected_far_on, dr_col].to_numpy(float),
                off_pairs_far.loc[selected_far_off, dr_col].to_numpy(float),
                bins_dr, n_off_windows,
            )
            ax.errorbar(
                centers_dr, density_near, yerr=error_near, fmt=marker_near,
                ms=3.2, color=color_near, alpha=0.85, label=f"{diagnostic['tag']} Near",
            )
            ax.errorbar(
                centers_dr, density_far, yerr=error_far, fmt=marker_far,
                ms=3.2, color=color_far, alpha=0.75, label=f"{diagnostic['tag']} Far",
            )
        ax.set_xlabel(f"Prompt–Delayed Distance ({dr_col})")
        ax.set_ylabel("Normalized Density")
        ax.set_title("Spatial Separation After Subtraction")
        ax.legend(fontsize=7.8)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Set COL_DR to distance column", ha="center", va="center")

    fig.tight_layout()
    plt.show()
    figures.append(fig)

    score_bins = np.linspace(0.0, 1.0, 51)
    score_centers = 0.5 * (score_bins[:-1] + score_bins[1:])
    fig, axes = plt.subplots(
        1, len(cache), figsize=(6.3 * len(cache), 4.6), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes)
    for ax, diagnostic in zip(axes, cache):
        h_near_on, _ = np.histogram(diagnostic["p_on_n"], bins=score_bins)
        h_near_off, _ = np.histogram(diagnostic["p_off_n"], bins=score_bins)
        h_far_on, _ = np.histogram(diagnostic["p_on_f"], bins=score_bins)
        h_far_off, _ = np.histogram(diagnostic["p_off_f"], bins=score_bins)

        ax.step(
            score_centers, np.maximum(h_near_on, 0.5), where="mid",
            color="tab:blue", lw=1.6, label="Near on-time",
        )
        ax.step(
            score_centers, np.maximum(h_near_off / n_off_windows, 0.5), where="mid",
            color="tab:blue", lw=1.2, linestyle="--", alpha=0.75, label="Near off / K",
        )
        ax.step(
            score_centers, np.maximum(h_far_on, 0.5), where="mid",
            color="tab:red", lw=1.6, label="Far on-time",
        )
        ax.step(
            score_centers, np.maximum(h_far_off / n_off_windows, 0.5), where="mid",
            color="tab:red", lw=1.2, linestyle="--", alpha=0.75, label="Far off / K",
        )
        ax.axvline(
            diagnostic["thr"], color="black", linestyle=":", lw=1.4,
            label=rf"$T^* = {diagnostic['thr']:.4f}$",
        )
        ax.set_yscale("log")
        ax.set_ylim(1.0, None)
        ax.set_xlabel(r"Raw Classifier Score $p_0$")
        ax.set_title(f"{diagnostic['tag']}: Raw Score Distribution (On vs. Off / K)")
        ax.legend(ncol=2, fontsize=8)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("Counts / 0.02 (log scale)")
    fig.tight_layout()
    plt.show()
    figures.append(fig)

    return tuple(figures)