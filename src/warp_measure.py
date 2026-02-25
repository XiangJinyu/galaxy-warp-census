"""
Warp Measurement Pipeline
==========================
Core algorithms for measuring galaxy disk warps from 2D images of edge-on galaxies.

Method:
1. Detect and mask foreground stars / artifacts
2. Determine galaxy major axis orientation (position angle)
3. Rotate image to align major axis horizontally
4. Extract vertical brightness profiles at each radial position
5. Trace the disk midplane as a function of radius
6. Fit warp parameters (amplitude, onset radius, asymmetry)
7. Classify warp morphology (S-type, U-type, L-type, N-type)

References:
- Jimenez-Vicente et al. (1997) - warp parameterization
- Sanchez-Saavedra et al. (1990, 2003) - warp classification
- Reshetnikov & Combes (1998) - statistical methodology
"""

import numpy as np
from scipy import ndimage, optimize, signal
from scipy.interpolate import UnivariateSpline
import warnings
import logging

from . import config

logger = logging.getLogger(__name__)


# =============================================================================
# Image Preprocessing
# =============================================================================


def estimate_background(image, box_size=64):
    """
    Estimate and subtract the sky background using sigma-clipped statistics
    in corner regions of the image. Handles rotated images with zero-padded corners.
    """
    ny, nx = image.shape
    corner_size = min(box_size, ny // 4, nx // 4)

    corners = np.concatenate(
        [
            image[:corner_size, :corner_size].ravel(),
            image[:corner_size, -corner_size:].ravel(),
            image[-corner_size:, :corner_size].ravel(),
            image[-corner_size:, -corner_size:].ravel(),
        ]
    )

    # Remove exact zeros (rotation padding) and NaNs
    corners = corners[np.isfinite(corners) & (corners != 0)]

    if len(corners) < 10:
        # Corners are all zeros/NaN (rotated image) — use edge strips instead
        # Sample from top/bottom rows, excluding zeros
        edge_rows = np.concatenate(
            [
                image[ny // 6, :].ravel(),
                image[-ny // 6, :].ravel(),
                image[:, nx // 6].ravel(),
                image[:, -nx // 6].ravel(),
            ]
        )
        corners = edge_rows[np.isfinite(edge_rows) & (edge_rows != 0)]

    if len(corners) < 10:
        # Still not enough — estimate from the full image, excluding bright pixels
        all_pix = image.ravel()
        all_pix = all_pix[np.isfinite(all_pix) & (all_pix != 0)]
        if len(all_pix) == 0:
            return 0.0, 1e-6
        med = np.median(all_pix)
        # Use pixels below median as background estimate
        bg_pix = all_pix[all_pix < med + np.std(all_pix)]
        return float(np.median(bg_pix)), max(float(np.std(bg_pix)), 1e-6)

    # Sigma-clipped mean
    for _ in range(3):
        med = np.nanmedian(corners)
        std = np.nanstd(corners)
        if std == 0:
            break
        mask = np.abs(corners - med) < 3 * std
        if mask.sum() < 5:
            break
        corners = corners[mask]

    bg_level = float(np.nanmedian(corners)) if len(corners) > 0 else 0.0
    bg_rms = float(np.nanstd(corners)) if len(corners) > 0 else 1e-6
    bg_rms = max(bg_rms, 1e-6)  # prevent division by zero

    return bg_level, bg_rms


def detect_sources(image, bg_rms, threshold_sigma=5, min_area=9):
    """
    Simple source detection for masking foreground stars.
    Uses connected-component labeling above a threshold.
    """
    threshold = threshold_sigma * bg_rms
    binary = image > threshold

    # Label connected components
    labeled, n_sources = ndimage.label(binary)

    # Create mask for small, round sources (likely stars, not the galaxy)
    star_mask = np.zeros_like(image, dtype=bool)

    for i in range(1, n_sources + 1):
        component = labeled == i
        area = component.sum()

        if area < min_area:
            continue

        # Compute shape properties
        coords = np.argwhere(component)
        if len(coords) < 3:
            continue

        # Bounding box aspect ratio
        y_range = coords[:, 0].max() - coords[:, 0].min() + 1
        x_range = coords[:, 1].max() - coords[:, 1].min() + 1

        aspect = max(y_range, x_range) / (min(y_range, x_range) + 1)

        # Stars are roughly round (aspect < 2) and small
        # The galaxy itself is very elongated (aspect >> 2)
        if aspect < 2.5 and area < 500:
            star_mask |= component

    return star_mask


def mask_foreground_stars(image, bg_rms):
    """Create a mask for foreground stars and interpolate over them."""
    star_mask = detect_sources(image, bg_rms)

    # Dilate the mask slightly
    star_mask = ndimage.binary_dilation(star_mask, iterations=2)

    # Interpolate masked regions
    image_clean = image.copy()
    if star_mask.any():
        # Replace masked pixels with local median
        image_clean[star_mask] = np.nan
        # Fill NaNs with median filter
        kernel_size = 11
        median_img = ndimage.median_filter(image, size=kernel_size)
        image_clean[star_mask] = median_img[star_mask]

    return image_clean, star_mask


# =============================================================================
# Galaxy Orientation
# =============================================================================


def measure_position_angle(image, bg_level=0):
    """
    Measure the position angle of the galaxy major axis using
    second-order intensity moments.

    Returns PA in degrees (measured from +x axis, counterclockwise).
    """
    img = image - bg_level
    img[img < 0] = 0

    ny, nx = img.shape
    y, x = np.mgrid[:ny, :nx]

    total = img.sum()
    if total <= 0:
        return 0.0

    # Centroid
    xc = (x * img).sum() / total
    yc = (y * img).sum() / total

    # Second moments
    dx = x - xc
    dy = y - yc

    Mxx = (dx**2 * img).sum() / total
    Myy = (dy**2 * img).sum() / total
    Mxy = (dx * dy * img).sum() / total

    # Position angle from moments
    pa_rad = 0.5 * np.arctan2(2 * Mxy, Mxx - Myy)

    return np.degrees(pa_rad)


def rotate_to_horizontal(image, pa_deg):
    """
    Rotate the image so the galaxy major axis is horizontal.
    Uses bilinear interpolation.
    """
    # Rotate by -PA to align horizontally
    rotated = ndimage.rotate(
        image, -pa_deg, reshape=True, order=1, mode="constant", cval=0
    )
    return rotated


# =============================================================================
# Midplane Tracing
# =============================================================================


def find_galaxy_extent(image, bg_rms, threshold_sigma=1.0):
    """
    Find the horizontal extent of the galaxy in a rotated (horizontal) image.
    Returns (x_left, x_right, y_center) in pixel coordinates.

    Robust approach: use the image center as initial guess, then refine.
    Handles NaNs from rotation and foreground contamination.
    """
    ny, nx = image.shape

    # Replace NaNs with 0
    img = np.nan_to_num(image, nan=0.0)

    # Pass 1: find approximate vertical center
    # Use central third of image, collapse horizontally
    x_third = nx // 3
    central_strip = img[:, x_third : 2 * x_third]
    vertical_profile_init = np.sum(np.maximum(central_strip, 0), axis=1)

    # Smooth the vertical profile to avoid noise peaks
    vp_smooth = ndimage.uniform_filter1d(vertical_profile_init, 5)
    y_center = int(np.argmax(vp_smooth))

    # Sanity check: y_center should be near image center for edge-on galaxies
    if abs(y_center - ny // 2) > ny // 3:
        y_center = ny // 2  # fallback to image center

    # Pass 2: create radial profile by summing a narrow vertical strip around center
    half_strip = min(20, ny // 6)
    y_lo = max(0, y_center - half_strip)
    y_hi = min(ny, y_center + half_strip + 1)

    radial_profile = np.sum(np.maximum(img[y_lo:y_hi, :], 0), axis=0)

    # Smooth
    kernel_size = 5
    radial_smooth = ndimage.uniform_filter1d(radial_profile, kernel_size)

    # Find extent above threshold
    n_strip = y_hi - y_lo
    strip_noise = bg_rms * np.sqrt(max(n_strip, 1))
    threshold = threshold_sigma * strip_noise
    above = radial_smooth > threshold

    if not above.any():
        return nx // 4, 3 * nx // 4, ny // 2

    x_indices = np.where(above)[0]
    x_left = int(x_indices[0])
    x_right = int(x_indices[-1])

    # Minimum galaxy length sanity check
    if x_right - x_left < 20:
        return nx // 4, 3 * nx // 4, ny // 2

    # Refine vertical center using the detected horizontal range
    x_mid = (x_left + x_right) // 2
    x_range = max((x_right - x_left) // 4, 10)
    vertical_profile = np.sum(
        np.maximum(img[:, max(0, x_mid - x_range) : min(nx, x_mid + x_range)], 0),
        axis=1,
    )
    vp_refined = ndimage.uniform_filter1d(vertical_profile, 5)
    y_center = int(np.argmax(vp_refined))

    # Final sanity check on y_center
    if abs(y_center - ny // 2) > ny // 3:
        y_center = ny // 2

    return x_left, x_right, y_center


def trace_midplane(
    image,
    bg_rms,
    x_left,
    x_right,
    y_center,
    bin_width=None,
    snr_threshold=None,
    method="gaussian",
):
    """
    Trace the disk midplane by fitting vertical profiles at each radial position.

    Args:
        image: 2D array (galaxy aligned horizontally)
        bg_rms: Background RMS noise
        x_left, x_right: Horizontal extent of galaxy
        y_center: Approximate vertical center
        bin_width: Radial bin width in pixels
        snr_threshold: Minimum S/N per bin
        method: 'gaussian' (fit Gaussian), 'centroid' (intensity-weighted mean),
                or 'peak' (parabolic peak interpolation)

    Returns:
        r_bins: Array of radial positions (pixels, relative to center)
        z_midplane: Array of midplane positions (pixels, relative to center)
        z_err: Array of midplane position errors
        snr: Array of S/N per bin
    """
    if bin_width is None:
        bin_width = config.MIDPLANE_BIN_WIDTH_PIX
    if snr_threshold is None:
        snr_threshold = config.MIN_SNR_PER_BIN

    ny, nx = image.shape
    x_center = (x_left + x_right) / 2.0

    # Define vertical extraction window
    vert_half_window = min(ny // 4, 80)  # pixels above/below center
    y_lo = max(0, int(y_center - vert_half_window))
    y_hi = min(ny, int(y_center + vert_half_window))

    # Radial bins
    n_bins = int((x_right - x_left) / bin_width)
    bin_edges = np.linspace(x_left, x_right, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    r_bins = []
    z_midplane = []
    z_err = []
    snr_list = []

    y_grid = np.arange(y_lo, y_hi)

    for i in range(n_bins):
        xl = int(bin_edges[i])
        xr = int(bin_edges[i + 1])

        if xr <= xl:
            continue

        # Extract vertical profile (median over radial bin)
        strip = image[y_lo:y_hi, xl:xr]
        if strip.size == 0:
            continue

        profile = np.nanmedian(strip, axis=1)

        # S/N check
        peak_flux = np.nanmax(profile)
        local_snr = peak_flux / bg_rms if bg_rms > 0 else 0

        if local_snr < snr_threshold:
            continue

        # Measure midplane position
        if method == "gaussian":
            z_pos, z_uncertainty = _fit_gaussian_midplane(y_grid, profile, y_center)
        elif method == "centroid":
            z_pos, z_uncertainty = _centroid_midplane(y_grid, profile, bg_rms)
        elif method == "peak":
            z_pos, z_uncertainty = _peak_midplane(y_grid, profile)
        else:
            raise ValueError(f"Unknown method: {method}")

        if z_pos is not None and np.isfinite(z_pos):
            r_bins.append(bin_centers[i] - x_center)
            z_midplane.append(z_pos - y_center)
            z_err.append(z_uncertainty)
            snr_list.append(local_snr)

    return (np.array(r_bins), np.array(z_midplane), np.array(z_err), np.array(snr_list))


def _fit_gaussian_midplane(y_grid, profile, y_guess):
    """Fit a Gaussian to the vertical profile to find midplane."""
    try:
        # Initial guesses
        amp = np.nanmax(profile)
        bg = np.nanmin(profile)
        sigma_guess = 5.0  # pixels

        def gaussian(y, amp, center, sigma, bg):
            return amp * np.exp(-0.5 * ((y - center) / sigma) ** 2) + bg

        p0 = [amp - bg, y_guess, sigma_guess, bg]
        bounds = (
            [0, y_grid[0], 1, -np.inf],
            [np.inf, y_grid[-1], len(y_grid) / 2, np.inf],
        )

        popt, pcov = optimize.curve_fit(
            gaussian, y_grid, profile, p0=p0, bounds=bounds, maxfev=500
        )

        center = popt[1]
        center_err = np.sqrt(pcov[1, 1]) if pcov[1, 1] > 0 else 1.0

        return center, center_err

    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        # Fallback to centroid
        return _centroid_midplane(y_grid, profile, 0)


def _centroid_midplane(y_grid, profile, bg_rms):
    """Intensity-weighted centroid of the vertical profile."""
    weights = np.maximum(profile - bg_rms, 0)
    total = weights.sum()

    if total <= 0:
        return None, np.inf

    center = (y_grid * weights).sum() / total
    # Uncertainty from weighted variance
    var = ((y_grid - center) ** 2 * weights).sum() / total
    center_err = np.sqrt(var / total) if total > 0 else np.inf

    return center, max(center_err, 0.1)


def _peak_midplane(y_grid, profile):
    """Parabolic interpolation around the peak."""
    idx = np.argmax(profile)

    if idx == 0 or idx == len(profile) - 1:
        return y_grid[idx], 1.0

    # Parabolic interpolation
    y1, y2, y3 = profile[idx - 1], profile[idx], profile[idx + 1]
    denom = y1 - 2 * y2 + y3

    if abs(denom) < 1e-10:
        return y_grid[idx], 1.0

    delta = 0.5 * (y1 - y3) / denom
    center = y_grid[idx] + delta * (y_grid[1] - y_grid[0])

    return center, 0.5


# =============================================================================
# Warp Parameter Fitting
# =============================================================================


def smooth_midplane(r_bins, z_midplane, sigma=None):
    """Smooth the midplane curve with a Gaussian kernel."""
    if sigma is None:
        sigma = config.SMOOTHING_KERNEL_PIX

    if len(r_bins) < 5:
        return z_midplane

    # Sort by radius
    sort_idx = np.argsort(r_bins)
    r_sorted = r_bins[sort_idx]
    z_sorted = z_midplane[sort_idx]

    # Gaussian smoothing in radius space
    dr = np.median(np.diff(r_sorted))
    if dr <= 0:
        return z_midplane

    kernel_width = max(1, int(sigma / dr))
    z_smooth = ndimage.uniform_filter1d(z_sorted, kernel_width)

    # Restore original order
    z_out = np.empty_like(z_midplane)
    z_out[sort_idx] = z_smooth

    return z_out


def fit_warp_model(r_bins, z_midplane, z_err=None, pixel_scale=None):
    """
    Fit a warp model to the midplane curve.

    Model: z(r) = z0 + slope * r + A * max(0, |r| - R_w)^alpha * sign(r)

    This captures:
    - z0: vertical offset of inner disk
    - slope: tilt of inner disk
    - A: warp amplitude
    - R_w: warp onset radius
    - alpha: warp shape (typically ~1-2)

    The sign(r) factor creates the S-shape (integral-sign) warp.
    For U-shape warps, both sides bend the same way.

    Returns dict with warp parameters.
    """
    if pixel_scale is None:
        pixel_scale = config.PIXEL_SCALE

    if len(r_bins) < config.MIN_RADIAL_BINS:
        return _null_warp_result()

    # Normalize coordinates
    r_max = np.max(np.abs(r_bins))
    if r_max == 0:
        return _null_warp_result()

    r_norm = r_bins / r_max
    z_norm = z_midplane / r_max  # Same normalization for z

    if z_err is not None and np.all(np.isfinite(z_err)):
        weights = 1.0 / (z_err / r_max + 0.01)
    else:
        weights = np.ones_like(r_norm)

    # === Fit 1: Simple linear (no warp) ===
    try:
        p_lin = np.polyfit(r_norm, z_norm, 1, w=weights)
        z_lin = np.polyval(p_lin, r_norm)
        resid_lin = z_norm - z_lin
        chi2_lin = np.sum(weights * resid_lin**2)
    except:
        return _null_warp_result()

    # === Fit 2: S-warp model ===
    def s_warp_model(r, z0, slope, A_left, A_right, rw_frac, alpha):
        """S-type warp: opposite bending on each side."""
        z = z0 + slope * r
        rw = max(rw_frac, 0.1)  # minimum onset radius fraction

        left_mask = r < -rw
        right_mask = r > rw

        z_warp = np.zeros_like(r)
        z_warp[left_mask] = -A_left * (np.abs(r[left_mask]) - rw) ** max(alpha, 0.5)
        z_warp[right_mask] = A_right * (r[right_mask] - rw) ** max(alpha, 0.5)

        return z + z_warp

    try:
        p0_s = [np.median(z_norm), 0, 0.1, 0.1, 0.5, 1.5]
        bounds_s = ([-0.5, -1, 0, 0, 0.1, 0.5], [0.5, 1, 2, 2, 0.95, 3.0])
        popt_s, pcov_s = optimize.curve_fit(
            s_warp_model,
            r_norm,
            z_norm,
            p0=p0_s,
            bounds=bounds_s,
            sigma=1.0 / weights,
            maxfev=2000,
        )
        z_s = s_warp_model(r_norm, *popt_s)
        resid_s = z_norm - z_s
        chi2_s = np.sum(weights * resid_s**2)

        s_warp_params = {
            "z0": popt_s[0] * r_max,
            "slope": popt_s[1],
            "A_left": popt_s[2] * r_max * pixel_scale,  # arcsec
            "A_right": popt_s[3] * r_max * pixel_scale,  # arcsec
            "R_onset_frac": popt_s[4],
            "R_onset_pix": popt_s[4] * r_max,
            "alpha": popt_s[5],
        }
    except (RuntimeError, ValueError):
        chi2_s = np.inf
        s_warp_params = None

    # === Fit 3: U-warp model ===
    def u_warp_model(r, z0, slope, A, rw_frac, alpha):
        """U-type warp: same bending on both sides."""
        z = z0 + slope * r
        rw = max(rw_frac, 0.1)

        mask = np.abs(r) > rw
        z_warp = np.zeros_like(r)
        z_warp[mask] = A * (np.abs(r[mask]) - rw) ** max(alpha, 0.5)

        return z + z_warp

    try:
        p0_u = [np.median(z_norm), 0, 0.1, 0.5, 1.5]
        bounds_u = ([-0.5, -1, -2, 0.1, 0.5], [0.5, 1, 2, 0.95, 3.0])
        popt_u, pcov_u = optimize.curve_fit(
            u_warp_model,
            r_norm,
            z_norm,
            p0=p0_u,
            bounds=bounds_u,
            sigma=1.0 / weights,
            maxfev=2000,
        )
        z_u = u_warp_model(r_norm, *popt_u)
        resid_u = z_norm - z_u
        chi2_u = np.sum(weights * resid_u**2)

        u_warp_params = {
            "z0": popt_u[0] * r_max,
            "slope": popt_u[1],
            "A_u": popt_u[2] * r_max * pixel_scale,  # arcsec
            "R_onset_frac": popt_u[3],
            "R_onset_pix": popt_u[3] * r_max,
            "alpha": popt_u[4],
        }
    except (RuntimeError, ValueError):
        chi2_u = np.inf
        u_warp_params = None

    # === Model selection ===
    n_data = len(r_bins)
    k_lin = 2
    k_s = 6
    k_u = 5

    # Compute RSS (residual sum of squares) for proper BIC
    rss_lin = np.sum(resid_lin**2)

    if s_warp_params is not None:
        z_s = s_warp_model(r_norm, *popt_s)
        rss_s = np.sum((z_norm - z_s) ** 2)
    else:
        rss_s = np.inf

    if u_warp_params is not None:
        z_u = u_warp_model(r_norm, *popt_u)
        rss_u = np.sum((z_norm - z_u) ** 2)
    else:
        rss_u = np.inf

    # BIC = n * ln(RSS/n) + k * ln(n)  [standard Gaussian BIC]
    def _bic(rss, k, n):
        if rss <= 0 or n <= k:
            return np.inf
        return n * np.log(rss / n) + k * np.log(n)

    bic_lin = _bic(rss_lin, k_lin, n_data)
    bic_s = _bic(rss_s, k_s, n_data) if np.isfinite(rss_s) else np.inf
    bic_u = _bic(rss_u, k_u, n_data) if np.isfinite(rss_u) else np.inf

    # F-test for warp significance: compare S-warp vs linear
    dof_lin = n_data - k_lin
    dof_s = n_data - k_s

    if dof_s > 0 and dof_lin > 0 and rss_s > 0 and rss_lin > 0 and np.isfinite(rss_s):
        f_stat = ((rss_lin - rss_s) / (k_s - k_lin)) / (rss_s / dof_s)
        from scipy.stats import f as f_dist

        p_value = 1.0 - f_dist.cdf(max(f_stat, 0), k_s - k_lin, dof_s)
    else:
        f_stat = 0
        p_value = 1.0

    # Determine best model and warp classification
    # Criteria:
    #   1. delta_BIC > threshold (statistical evidence)
    #   2. F-test p < 0.01 (significance)
    #   3. Warp amplitude must be physically reasonable (not hitting bounds)
    #   4. Maximum midplane deviation in the data must exceed noise-based threshold
    DBIC_THRESHOLD = 10.0
    P_VALUE_THRESHOLD = 0.01

    # Compute maximum observed midplane deviation (in normalized units)
    z_range = np.max(z_midplane) - np.min(z_midplane)  # pixels
    z_range_arcsec = z_range * pixel_scale

    # Warp detection requires midplane deviation > threshold
    # This is a physical floor that prevents noise-induced false detections
    # 0.5 arcsec ~ 2 pixels at 0.262"/pix, safely above noise floor
    MIN_WARP_RANGE_ARCSEC = 0.5

    # Check for fits hitting parameter bounds (degenerate fits)
    def _fit_is_valid(params, bounds_hi_frac=0.95):
        """Check if S-warp fit params are not at boundaries."""
        if params is None:
            return False
        for key in ["A_left", "A_right"]:
            if key in params:
                # Amplitude should be < 95% of r_max * pixel_scale (the bound)
                if abs(params[key]) > bounds_hi_frac * r_max * pixel_scale:
                    return False
        return True

    best_model = "linear"

    # Check S-warp
    s_valid = (
        _fit_is_valid(s_warp_params)
        and (bic_lin - bic_s) > DBIC_THRESHOLD
        and p_value < P_VALUE_THRESHOLD
        and z_range_arcsec > MIN_WARP_RANGE_ARCSEC
    )

    # Check U-warp
    u_valid = (
        u_warp_params is not None
        and (bic_lin - bic_u) > DBIC_THRESHOLD
        and z_range_arcsec > MIN_WARP_RANGE_ARCSEC
    )
    if u_valid:
        u_amp = abs(u_warp_params.get("A_u", 0))
        u_valid = u_valid and u_amp < 0.95 * r_max * pixel_scale  # not at boundary

    if s_valid and u_valid:
        best_model = "S-warp" if bic_s <= bic_u else "U-warp"
    elif s_valid:
        best_model = "S-warp"
    elif u_valid:
        best_model = "U-warp"

    # Compute final warp parameters
    result = {
        "is_warped": best_model != "linear",
        "warp_type": best_model,
        "bic_linear": bic_lin,
        "bic_s_warp": bic_s,
        "bic_u_warp": bic_u,
        "delta_bic_s": bic_lin - bic_s,
        "delta_bic_u": bic_lin - bic_u,
        "f_statistic": f_stat,
        "p_value": p_value,
        "n_radial_bins": n_data,
        "r_max_pix": r_max,
        "r_max_arcsec": r_max * pixel_scale,
        "rss_linear": rss_lin,
        "rss_s_warp": rss_s,
        "rss_u_warp": rss_u,
    }

    if best_model == "S-warp" and s_warp_params is not None:
        result.update(
            {
                "warp_amplitude_arcsec": max(
                    s_warp_params["A_left"], s_warp_params["A_right"]
                ),
                "warp_amplitude_left_arcsec": s_warp_params["A_left"],
                "warp_amplitude_right_arcsec": s_warp_params["A_right"],
                "warp_onset_frac": s_warp_params["R_onset_frac"],
                "warp_onset_arcsec": s_warp_params["R_onset_pix"] * pixel_scale,
                "warp_alpha": s_warp_params["alpha"],
                "warp_asymmetry": min(s_warp_params["A_left"], s_warp_params["A_right"])
                / (max(s_warp_params["A_left"], s_warp_params["A_right"]) + 1e-10),
            }
        )
    elif best_model == "U-warp" and u_warp_params is not None:
        result.update(
            {
                "warp_amplitude_arcsec": abs(u_warp_params["A_u"]),
                "warp_amplitude_left_arcsec": abs(u_warp_params["A_u"]),
                "warp_amplitude_right_arcsec": abs(u_warp_params["A_u"]),
                "warp_onset_frac": u_warp_params["R_onset_frac"],
                "warp_onset_arcsec": u_warp_params["R_onset_pix"] * pixel_scale,
                "warp_alpha": u_warp_params["alpha"],
                "warp_asymmetry": 1.0,  # Symmetric by definition
            }
        )
    else:
        result.update(
            {
                "warp_amplitude_arcsec": 0.0,
                "warp_amplitude_left_arcsec": 0.0,
                "warp_amplitude_right_arcsec": 0.0,
                "warp_onset_frac": np.nan,
                "warp_onset_arcsec": np.nan,
                "warp_alpha": np.nan,
                "warp_asymmetry": np.nan,
            }
        )

    # Store midplane data for diagnostics
    result["midplane_r_pix"] = r_bins.tolist()
    result["midplane_z_pix"] = z_midplane.tolist()

    return result


def _null_warp_result():
    """Return a null result when measurement is not possible."""
    return {
        "is_warped": False,
        "warp_type": "unmeasurable",
        "warp_amplitude_arcsec": np.nan,
        "warp_amplitude_left_arcsec": np.nan,
        "warp_amplitude_right_arcsec": np.nan,
        "warp_onset_frac": np.nan,
        "warp_onset_arcsec": np.nan,
        "warp_alpha": np.nan,
        "warp_asymmetry": np.nan,
        "bic_linear": np.nan,
        "bic_s_warp": np.nan,
        "bic_u_warp": np.nan,
        "delta_bic_s": np.nan,
        "delta_bic_u": np.nan,
        "f_statistic": np.nan,
        "p_value": np.nan,
        "n_radial_bins": 0,
        "r_max_pix": np.nan,
        "r_max_arcsec": np.nan,
        "rss_linear": np.nan,
        "rss_s_warp": np.nan,
        "rss_u_warp": np.nan,
        "midplane_r_pix": [],
        "midplane_z_pix": [],
    }


# =============================================================================
# Main Measurement Function
# =============================================================================


def measure_warp(
    image_data, pixel_scale=None, pa_deg=None, method="gaussian", verbose=False
):
    """
    Complete warp measurement pipeline for a single galaxy image.

    Args:
        image_data: 2D numpy array (galaxy image)
        pixel_scale: arcsec/pixel (default from config)
        pa_deg: Position angle in degrees (if None, measured from image)
        method: Midplane fitting method ('gaussian', 'centroid', 'peak')
        verbose: Print diagnostic info

    Returns:
        dict with all warp parameters and diagnostics
    """
    if pixel_scale is None:
        pixel_scale = config.PIXEL_SCALE

    warnings.filterwarnings("ignore", category=RuntimeWarning)

    # Step 1: Background estimation
    bg_level, bg_rms = estimate_background(image_data)
    image = image_data - bg_level

    if verbose:
        logger.info(f"Background: level={bg_level:.2f}, rms={bg_rms:.4f}")

    # Step 2: Mask foreground stars
    image_clean, star_mask = mask_foreground_stars(image, bg_rms)

    if verbose:
        n_masked = star_mask.sum()
        logger.info(
            f"Masked {n_masked} pixels ({n_masked / image.size * 100:.1f}%) as foreground stars"
        )

    # Step 3: Measure position angle
    if pa_deg is None:
        pa_deg = measure_position_angle(image_clean, bg_level=0)

    if verbose:
        logger.info(f"Position angle: {pa_deg:.1f} deg")

    # Step 4: Rotate to horizontal
    image_rot = rotate_to_horizontal(image_clean, pa_deg)

    # Re-estimate background on rotated image (rotation adds edge artifacts)
    bg_level_rot, bg_rms_rot = estimate_background(image_rot)
    image_rot -= bg_level_rot

    # Step 5: Find galaxy extent
    x_left, x_right, y_center = find_galaxy_extent(image_rot, bg_rms_rot)

    if verbose:
        extent_arcsec = (x_right - x_left) * pixel_scale
        logger.info(
            f'Galaxy extent: x=[{x_left}, {x_right}] ({extent_arcsec:.0f}"), y_center={y_center}'
        )

    # Check minimum extent
    galaxy_length_pix = x_right - x_left
    if galaxy_length_pix < 20:
        if verbose:
            logger.warning("Galaxy too small for warp measurement")
        return _null_warp_result()

    # Step 6: Trace midplane
    r_bins, z_midplane, z_err, snr = trace_midplane(
        image_rot, bg_rms_rot, x_left, x_right, y_center, method=method
    )

    if verbose:
        logger.info(
            f"Midplane traced: {len(r_bins)} radial bins, "
            f"median SNR={np.median(snr):.1f}"
        )

    if len(r_bins) < config.MIN_RADIAL_BINS:
        if verbose:
            logger.warning(
                f"Too few radial bins ({len(r_bins)} < {config.MIN_RADIAL_BINS})"
            )
        return _null_warp_result()

    # Step 7: Smooth midplane
    z_smooth = smooth_midplane(r_bins, z_midplane)

    # Step 8: Fit warp model
    result = fit_warp_model(r_bins, z_smooth, z_err, pixel_scale)

    # Add measurement metadata
    result["pa_deg"] = pa_deg
    result["bg_rms"] = bg_rms
    result["n_star_pixels_masked"] = int(star_mask.sum())
    result["galaxy_length_arcsec"] = galaxy_length_pix * pixel_scale
    result["median_snr"] = float(np.median(snr)) if len(snr) > 0 else 0

    if verbose:
        logger.info(
            f"Result: warped={result['is_warped']}, "
            f"type={result['warp_type']}, "
            f'amplitude={result["warp_amplitude_arcsec"]:.2f}"'
        )

    return result


# =============================================================================
# Synthetic Warp Generation (for validation)
# =============================================================================


def generate_synthetic_edge_on_galaxy(
    nx=256,
    ny=128,
    scale_length=60,
    scale_height=8,
    central_sb=1000,
    noise_level=5,
    warp_amplitude=0,
    warp_onset_frac=0.6,
    warp_type="S",
    seed=None,
):
    """
    Generate a synthetic edge-on galaxy image with optional warp.

    Used for pipeline validation and completeness testing.

    Args:
        nx, ny: Image dimensions
        scale_length: Exponential scale length (pixels)
        scale_height: Exponential scale height (pixels)
        central_sb: Central surface brightness (counts)
        noise_level: Gaussian noise RMS
        warp_amplitude: Maximum midplane displacement (pixels)
        warp_onset_frac: Fractional radius where warp begins
        warp_type: 'S' (integral-sign), 'U' (both sides same), or 'N' (no warp)
        seed: Random seed

    Returns:
        image: 2D array
        truth: dict with true warp parameters
    """
    if seed is not None:
        np.random.seed(seed)

    x = np.arange(nx) - nx / 2.0
    y = np.arange(ny) - ny / 2.0
    X, Y = np.meshgrid(x, y)

    # Warp function: midplane displacement z(r)
    R = np.abs(X)
    r_max = nx / 2.0
    r_onset = warp_onset_frac * r_max

    Z_warp = np.zeros_like(X)
    if warp_type == "S" and warp_amplitude > 0:
        # S-warp: opposite bending
        mask = R > r_onset
        Z_warp[mask] = (
            warp_amplitude
            * np.sign(X[mask])
            * ((R[mask] - r_onset) / (r_max - r_onset)) ** 1.5
        )
    elif warp_type == "U" and warp_amplitude > 0:
        # U-warp: same direction bending
        mask = R > r_onset
        Z_warp[mask] = warp_amplitude * ((R[mask] - r_onset) / (r_max - r_onset)) ** 1.5

    # Galaxy model: exponential disk with warp
    Y_warped = Y - Z_warp
    image = (
        central_sb
        * np.exp(-R / scale_length)
        * np.exp(-np.abs(Y_warped) / scale_height)
    )

    # Add noise
    image += np.random.normal(0, noise_level, image.shape)

    truth = {
        "warp_type": warp_type if warp_amplitude > 0 else "N",
        "warp_amplitude_pix": warp_amplitude,
        "warp_amplitude_arcsec": warp_amplitude * config.PIXEL_SCALE,
        "warp_onset_frac": warp_onset_frac,
        "scale_length_pix": scale_length,
        "scale_height_pix": scale_height,
        "noise_level": noise_level,
        "snr_central": central_sb / noise_level,
    }

    return image, truth
