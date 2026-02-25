"""
Statistical Analysis Module
============================
Compute warp statistics and correlations with galaxy properties.

Analysis includes:
1. Warp frequency (overall and by subsamples)
2. Warp amplitude distributions
3. Correlations with stellar mass, environment, morphology
4. Comparison with TNG50 simulation predictions
5. Bootstrap error estimation
"""

import numpy as np
import pandas as pd
from scipy import stats
import logging

from . import config

logger = logging.getLogger(__name__)


# =============================================================================
# Basic Statistics
# =============================================================================


def compute_warp_frequency(results, confidence=0.95):
    """
    Compute warp frequency with binomial confidence interval.

    Returns dict with frequency, CI, and counts.
    """
    mask_success = results["status"] == "success"
    n_total = mask_success.sum()
    n_warped = (mask_success & results["is_warped"]).sum()

    freq = n_warped / n_total if n_total > 0 else 0

    # Wilson score interval for binomial proportion
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    denom = 1 + z**2 / n_total
    center = (freq + z**2 / (2 * n_total)) / denom
    margin = z * np.sqrt(freq * (1 - freq) / n_total + z**2 / (4 * n_total**2)) / denom

    return {
        "n_total": int(n_total),
        "n_warped": int(n_warped),
        "frequency": freq,
        "ci_lower": max(0, center - margin),
        "ci_upper": min(1, center + margin),
        "confidence_level": confidence,
    }


def compute_warp_frequency_by_type(results):
    """Break down warp frequency by warp morphological type."""
    mask = results["status"] == "success"
    n_total = mask.sum()

    type_counts = results.loc[mask, "warp_type"].value_counts()

    breakdown = {}
    for wtype in ["S-warp", "U-warp", "linear", "unmeasurable"]:
        count = type_counts.get(wtype, 0)
        breakdown[wtype] = {
            "count": int(count),
            "fraction": count / n_total if n_total > 0 else 0,
        }

    return breakdown


def amplitude_distribution(results, n_bins=20):
    """Compute the distribution of warp amplitudes."""
    mask = (results["status"] == "success") & results["is_warped"]
    amplitudes = results.loc[mask, "warp_amplitude_arcsec"].dropna()

    if len(amplitudes) == 0:
        return None

    hist, bin_edges = np.histogram(amplitudes, bins=n_bins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    return {
        "amplitudes": amplitudes.values,
        "hist_counts": hist,
        "hist_bins": bin_centers,
        "bin_edges": bin_edges,
        "median": float(np.median(amplitudes)),
        "mean": float(np.mean(amplitudes)),
        "std": float(np.std(amplitudes)),
        "p16": float(np.percentile(amplitudes, 16)),
        "p84": float(np.percentile(amplitudes, 84)),
        "n_warped": len(amplitudes),
    }


def onset_radius_distribution(results, n_bins=15):
    """Distribution of warp onset radii (as fraction of galaxy extent)."""
    mask = (results["status"] == "success") & results["is_warped"]
    onsets = results.loc[mask, "warp_onset_frac"].dropna()

    if len(onsets) == 0:
        return None

    return {
        "onset_fracs": onsets.values,
        "median": float(np.median(onsets)),
        "mean": float(np.mean(onsets)),
        "std": float(np.std(onsets)),
        "n": len(onsets),
    }


# =============================================================================
# Correlations with Galaxy Properties
# =============================================================================


def warp_frequency_vs_property(results, property_col, n_bins=5, method="equal_number"):
    """
    Compute warp frequency as a function of a galaxy property.

    Args:
        results: DataFrame with measurements
        property_col: Column name for the property
        n_bins: Number of bins
        method: 'equal_number' or 'equal_width'

    Returns:
        dict with bin centers, frequencies, and errors
    """
    mask = (results["status"] == "success") & results[property_col].notna()
    df = results[mask].copy()

    if len(df) < n_bins * 5:
        logger.warning(
            f"Too few galaxies ({len(df)}) for {n_bins} bins in {property_col}"
        )
        n_bins = max(2, len(df) // 10)

    if method == "equal_number":
        df["bin"] = pd.qcut(df[property_col], n_bins, duplicates="drop")
    else:
        df["bin"] = pd.cut(df[property_col], n_bins)

    bin_stats = []
    for bin_label, group in df.groupby("bin", observed=True):
        n = len(group)
        n_warped = group["is_warped"].sum()
        freq = n_warped / n if n > 0 else 0

        # Wilson CI
        z = 1.96  # 95% CI
        denom = 1 + z**2 / n
        center = (freq + z**2 / (2 * n)) / denom
        margin = z * np.sqrt(freq * (1 - freq) / n + z**2 / (4 * n**2)) / denom

        bin_stats.append(
            {
                "bin": str(bin_label),
                "bin_center": group[property_col].median(),
                "bin_lo": group[property_col].min(),
                "bin_hi": group[property_col].max(),
                "n_total": n,
                "n_warped": n_warped,
                "frequency": freq,
                "freq_err_lo": max(0, center - margin),
                "freq_err_hi": min(1, center + margin),
            }
        )

    return pd.DataFrame(bin_stats)


def warp_amplitude_vs_property(results, property_col, n_bins=5):
    """Warp amplitude as a function of a galaxy property."""
    mask = (
        (results["status"] == "success")
        & results["is_warped"]
        & results[property_col].notna()
    )
    df = results[mask].copy()

    if len(df) < n_bins * 3:
        n_bins = max(2, len(df) // 5)

    df["bin"] = pd.qcut(df[property_col], n_bins, duplicates="drop")

    bin_stats = []
    for bin_label, group in df.groupby("bin", observed=True):
        amps = group["warp_amplitude_arcsec"].dropna()
        if len(amps) == 0:
            continue

        bin_stats.append(
            {
                "bin": str(bin_label),
                "bin_center": group[property_col].median(),
                "n": len(amps),
                "median_amplitude": float(np.median(amps)),
                "mean_amplitude": float(np.mean(amps)),
                "std_amplitude": float(np.std(amps)),
                "p16": float(np.percentile(amps, 16)),
                "p84": float(np.percentile(amps, 84)),
            }
        )

    return pd.DataFrame(bin_stats)


def correlation_test(results, property_col, warp_col="warp_amplitude_arcsec"):
    """
    Test correlation between a galaxy property and warp parameter.
    Uses Spearman rank correlation (non-parametric).
    """
    mask = (results["status"] == "success") & results["is_warped"]
    x = results.loc[mask, property_col].dropna()
    y = results.loc[mask, warp_col].dropna()

    # Align indices
    common = x.index.intersection(y.index)
    x = x[common]
    y = y[common]

    if len(x) < 5:
        return {"rho": np.nan, "p_value": np.nan, "n": len(x)}

    rho, p_val = stats.spearmanr(x, y)

    return {
        "property": property_col,
        "warp_param": warp_col,
        "spearman_rho": float(rho),
        "p_value": float(p_val),
        "n": len(x),
    }


# =============================================================================
# Bootstrap Error Estimation
# =============================================================================


def bootstrap_warp_frequency(results, n_bootstrap=None, seed=None):
    """Bootstrap estimation of warp frequency uncertainty."""
    if n_bootstrap is None:
        n_bootstrap = config.N_BOOTSTRAP
    if seed is None:
        seed = config.RANDOM_SEED

    rng = np.random.RandomState(seed)

    mask = results["status"] == "success"
    is_warped = results.loc[mask, "is_warped"].values
    n = len(is_warped)

    freqs = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        boot_idx = rng.choice(n, size=n, replace=True)
        freqs[i] = is_warped[boot_idx].mean()

    return {
        "frequency": float(is_warped.mean()),
        "bootstrap_mean": float(freqs.mean()),
        "bootstrap_std": float(freqs.std()),
        "bootstrap_p16": float(np.percentile(freqs, 16)),
        "bootstrap_p84": float(np.percentile(freqs, 84)),
        "bootstrap_p2.5": float(np.percentile(freqs, 2.5)),
        "bootstrap_p97.5": float(np.percentile(freqs, 97.5)),
    }


# =============================================================================
# KS Test for Observation-Simulation Comparison
# =============================================================================


def compare_distributions(obs_values, sim_values, label=""):
    """
    Compare observed and simulated distributions using KS and AD tests.
    """
    if len(obs_values) < 5 or len(sim_values) < 5:
        return {"label": label, "ks_stat": np.nan, "ks_pvalue": np.nan}

    ks_stat, ks_pval = stats.ks_2samp(obs_values, sim_values)

    try:
        ad_result = stats.anderson_ksamp([obs_values, sim_values])
        ad_stat = ad_result.statistic
        ad_pval = ad_result.pvalue
    except:
        ad_stat = np.nan
        ad_pval = np.nan

    return {
        "label": label,
        "n_obs": len(obs_values),
        "n_sim": len(sim_values),
        "ks_statistic": float(ks_stat),
        "ks_pvalue": float(ks_pval),
        "ad_statistic": float(ad_stat),
        "ad_pvalue": float(ad_pval),
        "obs_median": float(np.median(obs_values)),
        "sim_median": float(np.median(sim_values)),
        "obs_mean": float(np.mean(obs_values)),
        "sim_mean": float(np.mean(sim_values)),
    }


# =============================================================================
# Full Analysis
# =============================================================================


def run_full_analysis(results):
    """
    Run the complete statistical analysis suite.

    Args:
        results: DataFrame with warp measurement results

    Returns:
        dict with all analysis results
    """
    logger.info("=" * 60)
    logger.info("STATISTICAL ANALYSIS")
    logger.info("=" * 60)

    analysis = {}

    # 1. Overall warp frequency
    freq = compute_warp_frequency(results)
    analysis["warp_frequency"] = freq
    logger.info(
        f"Warp frequency: {freq['n_warped']}/{freq['n_total']} = "
        f"{freq['frequency']:.1%} ({freq['ci_lower']:.1%} - {freq['ci_upper']:.1%})"
    )

    # 2. Warp type breakdown
    type_breakdown = compute_warp_frequency_by_type(results)
    analysis["type_breakdown"] = type_breakdown
    for wtype, info in type_breakdown.items():
        logger.info(f"  {wtype}: {info['count']} ({info['fraction']:.1%})")

    # 3. Amplitude distribution
    amp_dist = amplitude_distribution(results)
    analysis["amplitude_distribution"] = amp_dist
    if amp_dist:
        logger.info(
            f'Amplitude distribution: median={amp_dist["median"]:.2f}", '
            f'mean={amp_dist["mean"]:.2f}", std={amp_dist["std"]:.2f}"'
        )

    # 4. Onset radius distribution
    onset_dist = onset_radius_distribution(results)
    analysis["onset_distribution"] = onset_dist
    if onset_dist:
        logger.info(f"Onset radius: median={onset_dist['median']:.2f} R/R_max")

    # 5. Bootstrap errors
    boot = bootstrap_warp_frequency(results)
    analysis["bootstrap"] = boot
    logger.info(
        f"Bootstrap frequency: {boot['bootstrap_mean']:.3f} +/- {boot['bootstrap_std']:.3f}"
    )

    # 6. Correlations with galaxy properties
    property_cols = ["b_over_a", "redshift", "abs_mag_r", "galaxy_length_arcsec"]
    correlations = {}
    for prop in property_cols:
        if prop in results.columns:
            corr = correlation_test(results, prop)
            correlations[prop] = corr
            if np.isfinite(corr["spearman_rho"]):
                logger.info(
                    f"Correlation with {prop}: rho={corr['spearman_rho']:.3f}, "
                    f"p={corr['p_value']:.4f}, n={corr['n']}"
                )
    analysis["correlations"] = correlations

    # 7. Warp frequency vs properties
    freq_vs_prop = {}
    for prop in property_cols:
        if prop in results.columns and results[prop].notna().sum() > 20:
            freq_vs = warp_frequency_vs_property(results, prop)
            freq_vs_prop[prop] = freq_vs.to_dict("records")
    analysis["frequency_vs_property"] = freq_vs_prop

    # Save analysis
    import json

    analysis_path = config.RESULTS_DIR / "analysis_results.json"

    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict("records")
        return obj

    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2, default=convert)

    logger.info(f"\nAnalysis results saved to {analysis_path}")

    return analysis
