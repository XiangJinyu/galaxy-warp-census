"""
Visualization Module
=====================
Generate publication-quality figures for the galaxy warp census paper.
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import json
import logging

from . import config

logger = logging.getLogger(__name__)

# Publication style
plt.rcParams.update(
    {
        "font.size": 12,
        "font.family": "serif",
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def plot_warp_examples(results, n_examples=6, save=True):
    """
    Plot example midplane curves for different warp types.
    Shows 2 S-warps, 2 U-warps, 2 non-warped galaxies.
    """
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    categories = {
        "S-warp": results[results["warp_type"] == "S-warp"],
        "U-warp": results[results["warp_type"] == "U-warp"],
        "No warp": results[results["warp_type"] == "linear"],
    }

    for col, (cat_name, cat_df) in enumerate(categories.items()):
        if len(cat_df) == 0:
            continue

        # Pick 2 examples (strongest and weakest warp for warped types)
        if cat_name != "No warp" and "warp_amplitude_arcsec" in cat_df.columns:
            cat_sorted = cat_df.sort_values("warp_amplitude_arcsec", ascending=False)
        else:
            cat_sorted = cat_df.sample(
                min(2, len(cat_df)), random_state=config.RANDOM_SEED
            )

        for row_idx in range(min(2, len(cat_sorted))):
            ax = axes[row_idx, col]
            entry = cat_sorted.iloc[row_idx]

            # Parse midplane data
            try:
                r_pix = (
                    json.loads(entry["midplane_r_pix"])
                    if isinstance(entry["midplane_r_pix"], str)
                    else entry["midplane_r_pix"]
                )
                z_pix = (
                    json.loads(entry["midplane_z_pix"])
                    if isinstance(entry["midplane_z_pix"], str)
                    else entry["midplane_z_pix"]
                )

                r_arcsec = np.array(r_pix) * config.PIXEL_SCALE
                z_arcsec = np.array(z_pix) * config.PIXEL_SCALE

                ax.plot(r_arcsec, z_arcsec, "k-", lw=1.5, alpha=0.7)
                ax.plot(r_arcsec, z_arcsec, "ko", ms=2, alpha=0.5)
                ax.axhline(0, color="gray", ls="--", lw=0.8, alpha=0.5)

                amp = entry.get("warp_amplitude_arcsec", 0)
                ax.set_title(f'{cat_name} (A={amp:.1f}")', fontsize=11)
            except:
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")

            ax.set_xlabel("R (arcsec)")
            ax.set_ylabel("z (arcsec)")

    fig.suptitle("Galaxy Midplane Profiles: Warp Examples", fontsize=14, y=1.02)
    plt.tight_layout()

    if save:
        path = config.FIGURES_DIR / "fig1_warp_examples.pdf"
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"))
        logger.info(f"Saved {path}")

    plt.close(fig)
    return fig


def plot_warp_frequency_overall(analysis, save=True):
    """
    Plot overall warp frequency with type breakdown (pie + bar chart).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Bar chart: warp types
    types = analysis.get("type_breakdown", {})
    labels = []
    counts = []
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#95a5a6"]

    for wtype in ["S-warp", "U-warp", "linear", "unmeasurable"]:
        if wtype in types:
            labels.append(wtype.replace("-", "\n"))
            counts.append(types[wtype]["count"])

    if counts:
        bars = ax1.bar(
            labels, counts, color=colors[: len(counts)], edgecolor="black", lw=0.8
        )
        for bar, count in zip(bars, counts):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1,
                f"{count}",
                ha="center",
                va="bottom",
                fontsize=10,
            )
        ax1.set_ylabel("Number of Galaxies")
        ax1.set_title("Warp Classification")

    # Overall frequency with CI
    freq_info = analysis.get("warp_frequency", {})
    freq = freq_info.get("frequency", 0)
    ci_lo = freq_info.get("ci_lower", 0)
    ci_hi = freq_info.get("ci_upper", 0)
    n_total = freq_info.get("n_total", 0)

    ax2.bar(
        ["Warped", "Not\nWarped"],
        [freq * 100, (1 - freq) * 100],
        color=["#e74c3c", "#3498db"],
        edgecolor="black",
        lw=0.8,
    )
    ax2.errorbar(
        0,
        freq * 100,
        yerr=[[freq * 100 - ci_lo * 100], [ci_hi * 100 - freq * 100]],
        fmt="none",
        color="black",
        capsize=5,
        lw=1.5,
    )
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title(f"Warp Frequency (N={n_total})")
    ax2.set_ylim(0, 100)

    plt.tight_layout()

    if save:
        path = config.FIGURES_DIR / "fig2_warp_frequency.pdf"
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"))
        logger.info(f"Saved {path}")

    plt.close(fig)
    return fig


def plot_amplitude_distribution(analysis, save=True):
    """Plot the distribution of warp amplitudes."""
    amp_dist = analysis.get("amplitude_distribution")
    if amp_dist is None:
        logger.warning("No amplitude distribution data")
        return None

    fig, ax = plt.subplots(figsize=(8, 5))

    amps = np.array(amp_dist["amplitudes"])

    ax.hist(
        amps,
        bins=20,
        color="#3498db",
        edgecolor="black",
        alpha=0.7,
        density=True,
        label="Observed",
    )

    # Mark median and percentiles
    median = amp_dist["median"]
    p16 = amp_dist["p16"]
    p84 = amp_dist["p84"]

    ax.axvline(median, color="red", ls="-", lw=2, label=f'Median = {median:.1f}"')
    ax.axvline(p16, color="red", ls="--", lw=1, alpha=0.5)
    ax.axvline(
        p84,
        color="red",
        ls="--",
        lw=1,
        alpha=0.5,
        label=f'16-84th pct: [{p16:.1f}, {p84:.1f}]"',
    )

    ax.set_xlabel("Warp Amplitude (arcsec)")
    ax.set_ylabel("Normalized Count")
    ax.set_title(f"Warp Amplitude Distribution (N={amp_dist['n_warped']})")
    ax.legend()

    plt.tight_layout()

    if save:
        path = config.FIGURES_DIR / "fig3_amplitude_distribution.pdf"
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"))
        logger.info(f"Saved {path}")

    plt.close(fig)
    return fig


def plot_warp_vs_property(
    results, analysis, property_col, property_label=None, save=True
):
    """
    Two-panel figure: warp frequency and amplitude vs a galaxy property.
    """
    if property_label is None:
        property_label = property_col

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    freq_data = analysis.get("frequency_vs_property", {}).get(property_col, [])

    if freq_data:
        df = pd.DataFrame(freq_data)
        ax1.errorbar(
            df["bin_center"],
            df["frequency"] * 100,
            yerr=[
                df["frequency"] * 100 - df["freq_err_lo"] * 100,
                df["freq_err_hi"] * 100 - df["frequency"] * 100,
            ],
            fmt="ko-",
            capsize=4,
            lw=1.5,
            ms=6,
        )
        ax1.set_ylabel("Warp Frequency (%)")
        ax1.set_xlabel(property_label)
        ax1.set_title(f"Warp Frequency vs {property_label}")

        # Annotate bin sizes
        for _, row in df.iterrows():
            ax1.annotate(
                f"n={int(row['n_total'])}",
                (row["bin_center"], row["frequency"] * 100),
                textcoords="offset points",
                xytext=(0, 10),
                fontsize=8,
                ha="center",
                alpha=0.7,
            )

    # Amplitude vs property
    mask = (
        (results["status"] == "success")
        & results["is_warped"]
        & results[property_col].notna()
    )
    if mask.sum() > 5:
        x = results.loc[mask, property_col]
        y = results.loc[mask, "warp_amplitude_arcsec"]

        ax2.scatter(x, y, s=15, alpha=0.4, color="#3498db", edgecolors="none")

        # Running median
        from scipy.ndimage import median_filter

        sort_idx = np.argsort(x)
        x_sorted = x.iloc[sort_idx].values
        y_sorted = y.iloc[sort_idx].values

        if len(x_sorted) > 10:
            window = max(5, len(x_sorted) // 5)
            y_median = median_filter(y_sorted, size=window)
            ax2.plot(x_sorted, y_median, "r-", lw=2, label="Running median")
            ax2.legend()

        ax2.set_xlabel(property_label)
        ax2.set_ylabel("Warp Amplitude (arcsec)")
        ax2.set_title(f"Warp Amplitude vs {property_label}")

    plt.tight_layout()

    if save:
        safe_name = property_col.replace("/", "_")
        path = config.FIGURES_DIR / f"fig_warp_vs_{safe_name}.pdf"
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"))
        logger.info(f"Saved {path}")

    plt.close(fig)
    return fig


def plot_validation_results(val_df, save=True):
    """Plot validation results: detection rates and amplitude recovery."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 1: Detection rate by category
    categories = val_df["category"].unique()
    detection_rates = []
    for cat in categories:
        mask = val_df["category"] == cat
        if cat == "No warp":
            # For no-warp, we want false positive rate
            rate = (~val_df.loc[mask, "measured_warped"]).mean()
            detection_rates.append(rate)
        else:
            rate = val_df.loc[mask, "measured_warped"].mean()
            detection_rates.append(rate)

    colors = ["#2ecc71" if r > 0.7 else "#e74c3c" for r in detection_rates]
    bars = axes[0].bar(
        range(len(categories)), detection_rates, color=colors, edgecolor="black", lw=0.8
    )
    axes[0].set_xticks(range(len(categories)))
    axes[0].set_xticklabels([c.replace(" ", "\n") for c in categories], fontsize=9)
    axes[0].set_ylabel("Detection Rate / True Negative Rate")
    axes[0].set_title("Pipeline Performance")
    axes[0].set_ylim(0, 1.1)
    axes[0].axhline(0.9, color="gray", ls="--", lw=0.8, alpha=0.5)

    for bar, rate in zip(bars, detection_rates):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.02,
            f"{rate:.0%}",
            ha="center",
            fontsize=9,
        )

    # Panel 2: Measured vs true amplitude
    mask_warped = val_df["true_type"] != "N"
    if mask_warped.sum() > 0:
        true_amp = val_df.loc[mask_warped, "true_amplitude_arcsec"]
        meas_amp = val_df.loc[mask_warped, "measured_amplitude_arcsec"]

        valid = np.isfinite(meas_amp) & np.isfinite(true_amp)
        axes[1].scatter(
            true_amp[valid], meas_amp[valid], s=15, alpha=0.4, color="#3498db"
        )

        lims = [0, max(true_amp[valid].max(), meas_amp[valid].max()) * 1.1]
        axes[1].plot(lims, lims, "k--", lw=1, alpha=0.5, label="1:1")
        axes[1].set_xlim(lims)
        axes[1].set_ylim(lims)
        axes[1].set_xlabel("True Amplitude (arcsec)")
        axes[1].set_ylabel("Measured Amplitude (arcsec)")
        axes[1].set_title("Amplitude Recovery")
        axes[1].legend()
        axes[1].set_aspect("equal")

    # Panel 3: Delta BIC distribution
    mask_detected = val_df["measured_warped"] == True
    if "delta_bic" in val_df.columns:
        for cat in ["S-warp strong", "No warp"]:
            mask = val_df["category"] == cat
            vals = val_df.loc[mask, "delta_bic"].dropna()
            vals = vals[np.isfinite(vals)]  # remove inf values
            if len(vals) > 0:
                axes[2].hist(
                    vals, bins=15, alpha=0.5, label=cat, edgecolor="black", lw=0.5
                )

        axes[2].axvline(6, color="red", ls="--", lw=1.5, label="Detection threshold")
        axes[2].set_xlabel(r"$\Delta$BIC (linear - S-warp)")
        axes[2].set_ylabel("Count")
        axes[2].set_title("Model Selection Diagnostic")
        axes[2].legend(fontsize=9)

    plt.tight_layout()

    if save:
        path = config.FIGURES_DIR / "fig_validation.pdf"
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"))
        logger.info(f"Saved {path}")

    plt.close(fig)
    return fig


def plot_onset_radius_distribution(analysis, save=True):
    """Plot distribution of warp onset radii."""
    onset = analysis.get("onset_distribution")
    if onset is None:
        return None

    fig, ax = plt.subplots(figsize=(7, 5))

    onsets = onset["onset_fracs"]
    ax.hist(
        onsets, bins=15, color="#2ecc71", edgecolor="black", alpha=0.7, density=True
    )
    ax.axvline(
        onset["median"],
        color="red",
        ls="-",
        lw=2,
        label=f"Median = {onset['median']:.2f}",
    )
    ax.set_xlabel("Warp Onset Radius (R / R$_{max}$)")
    ax.set_ylabel("Normalized Count")
    ax.set_title(f"Warp Onset Radius Distribution (N={onset['n']})")
    ax.legend()

    plt.tight_layout()

    if save:
        path = config.FIGURES_DIR / "fig_onset_distribution.pdf"
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"))
        logger.info(f"Saved {path}")

    plt.close(fig)
    return fig


def generate_all_figures(results, analysis):
    """Generate all publication figures."""
    logger.info("Generating publication figures...")

    figs = {}

    figs["warp_examples"] = plot_warp_examples(results)
    figs["warp_frequency"] = plot_warp_frequency_overall(analysis)
    figs["amplitude_dist"] = plot_amplitude_distribution(analysis)
    figs["onset_dist"] = plot_onset_radius_distribution(analysis)

    # Property correlations
    for prop, label in [
        ("b_over_a", "Axis Ratio (b/a)"),
        ("redshift", "Redshift"),
        ("galaxy_length_arcsec", "Galaxy Extent (arcsec)"),
    ]:
        if prop in results.columns:
            figs[f"warp_vs_{prop}"] = plot_warp_vs_property(
                results, analysis, prop, label
            )

    logger.info(f"Generated {len(figs)} figures in {config.FIGURES_DIR}")
    return figs
