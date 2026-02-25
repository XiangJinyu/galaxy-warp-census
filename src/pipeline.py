"""
Main Pipeline Runner
=====================
Orchestrates the full warp measurement pipeline:
1. Load sample catalog
2. For each galaxy: fetch image -> measure warp -> store result -> cleanup
3. Save results catalog
4. Run statistical analysis
"""

import numpy as np
import pandas as pd
import json
import time
import logging
from pathlib import Path
from datetime import datetime

from . import config
from .sample_selection import build_sample
from .image_fetcher import fetch_galaxy_image, cleanup_temp_files, check_temp_storage
from .warp_measure import measure_warp, generate_synthetic_edge_on_galaxy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.RESULTS_DIR / "pipeline.log"),
    ],
)
logger = logging.getLogger(__name__)


def run_validation(n_each=50, seed=42):
    """
    Run pipeline validation on synthetic galaxies with known warp properties.
    Tests completeness (true positive rate) and false positive rate.

    Args:
        n_each: Number of synthetic galaxies per category
        seed: Random seed

    Returns:
        DataFrame with validation results
    """
    logger.info("=" * 60)
    logger.info("VALIDATION: Testing pipeline on synthetic galaxies")
    logger.info("=" * 60)

    np.random.seed(seed)

    results = []

    categories = [
        ("S-warp strong", "S", 8.0),
        ("S-warp moderate", "S", 4.0),
        ("S-warp weak", "S", 2.0),
        ("U-warp moderate", "U", 5.0),
        ("No warp", "N", 0.0),
    ]

    for cat_name, warp_type, warp_amp in categories:
        logger.info(f"\n--- {cat_name} (type={warp_type}, amp={warp_amp} pix) ---")

        n_detected = 0
        n_correct_type = 0
        amp_errors = []

        for i in range(n_each):
            # Randomize galaxy parameters
            scale_length = np.random.uniform(40, 80)
            scale_height = np.random.uniform(4, 12)
            noise = np.random.uniform(3, 10)
            onset_frac = np.random.uniform(0.4, 0.7)

            actual_type = warp_type if warp_amp > 0 else "N"

            image, truth = generate_synthetic_edge_on_galaxy(
                nx=256,
                ny=128,
                scale_length=scale_length,
                scale_height=scale_height,
                central_sb=1000,
                noise_level=noise,
                warp_amplitude=warp_amp,
                warp_onset_frac=onset_frac,
                warp_type=warp_type,
                seed=seed + i * 1000 + hash(cat_name) % 10000,
            )

            # Measure
            result = measure_warp(image, pixel_scale=config.PIXEL_SCALE)

            # Check detection
            detected_as_warped = result["is_warped"]
            if actual_type != "N" and detected_as_warped:
                n_detected += 1
                # Check type
                if (result["warp_type"] == "S-warp" and actual_type == "S") or (
                    result["warp_type"] == "U-warp" and actual_type == "U"
                ):
                    n_correct_type += 1
            elif actual_type == "N" and not detected_as_warped:
                n_detected += 1  # correct non-detection

            # Amplitude error
            if actual_type != "N" and detected_as_warped:
                true_amp = truth["warp_amplitude_arcsec"]
                meas_amp = result["warp_amplitude_arcsec"]
                if np.isfinite(meas_amp):
                    amp_errors.append(meas_amp - true_amp)

            results.append(
                {
                    "category": cat_name,
                    "true_type": actual_type,
                    "true_amplitude_arcsec": truth["warp_amplitude_arcsec"],
                    "true_onset_frac": onset_frac,
                    "measured_warped": detected_as_warped,
                    "measured_type": result["warp_type"],
                    "measured_amplitude_arcsec": result["warp_amplitude_arcsec"],
                    "measured_onset_frac": result.get("warp_onset_frac", np.nan),
                    "delta_bic": result.get("delta_bic_s", np.nan),
                    "p_value": result.get("p_value", np.nan),
                    "snr": truth["snr_central"],
                }
            )

        # Report
        if actual_type != "N":
            detection_rate = n_detected / n_each
            type_accuracy = n_correct_type / max(n_detected, 1)
            logger.info(
                f"  Detection rate: {n_detected}/{n_each} = {detection_rate:.1%}"
            )
            logger.info(
                f"  Type accuracy: {n_correct_type}/{n_detected} = {type_accuracy:.1%}"
            )
            if amp_errors:
                logger.info(
                    f'  Amplitude bias: {np.mean(amp_errors):.3f}" '
                    f'(scatter: {np.std(amp_errors):.3f}")'
                )
        else:
            fp_rate = (n_each - n_detected) / n_each
            logger.info(
                f"  False positive rate: {n_each - n_detected}/{n_each} = {fp_rate:.1%}"
            )

    val_df = pd.DataFrame(results)
    val_path = config.RESULTS_DIR / "validation_results.csv"
    val_df.to_csv(val_path, index=False)
    logger.info(f"\nValidation results saved to {val_path}")

    return val_df


def process_single_galaxy(row, band=None):
    """
    Process a single galaxy: fetch image, measure warp, return result.

    Args:
        row: Series or dict with galaxy properties (ra, dec, diameter, etc.)
        band: Photometric band

    Returns:
        dict with warp measurement results + galaxy metadata
    """
    if band is None:
        band = config.PRIMARY_BAND

    ra = row.get("ra", row.get("RAJ2000"))
    dec = row.get("dec", row.get("DEJ2000"))

    if ra is None or dec is None:
        return {"status": "error", "error": "missing_coordinates"}

    # Determine angular size for cutout
    diameter = row.get("diameter_arcsec", row.get("amaj", 120))
    if isinstance(diameter, str):
        try:
            diameter = float(diameter)
        except:
            diameter = 120
    if pd.isna(diameter) or diameter <= 0:
        diameter = 120

    # Fetch image
    img_result = fetch_galaxy_image(ra, dec, diameter, band=band)

    if img_result is None:
        return {"status": "error", "error": "image_fetch_failed"}

    # Get PA from catalog if available
    pa = row.get("pa_deg", row.get("PA"))
    if pa is not None and pd.notna(pa):
        pa = float(pa)
    else:
        pa = None

    # Measure warp
    try:
        result = measure_warp(
            img_result["data"],
            pixel_scale=img_result["pixel_scale"],
            pa_deg=pa,
            method="gaussian",
            verbose=False,
        )
        result["status"] = "success"
    except Exception as e:
        logger.error(f"Warp measurement failed for RA={ra:.4f}, DEC={dec:.4f}: {e}")
        result = {"status": "error", "error": str(e)}

    # Add galaxy metadata
    result["ra"] = ra
    result["dec"] = dec
    result["band"] = band

    for key in ["name", "redshift", "b_over_a", "abs_mag_r", "distance_mpc"]:
        if key in row:
            result[key] = row[key]

    return result


def run_measurement_pipeline(
    sample=None, max_galaxies=None, start_idx=0, checkpoint_every=50
):
    """
    Run the full warp measurement pipeline on the galaxy sample.

    Implements streaming mode:
    - Process one galaxy at a time
    - Save results incrementally
    - Clean up temporary files periodically

    Args:
        sample: DataFrame with galaxy sample (if None, builds from scratch)
        max_galaxies: Maximum number to process (None = all)
        start_idx: Starting index (for resuming interrupted runs)
        checkpoint_every: Save checkpoint every N galaxies

    Returns:
        DataFrame with all results
    """
    logger.info("=" * 60)
    logger.info("WARP MEASUREMENT PIPELINE")
    logger.info(f"Started at {datetime.now().isoformat()}")
    logger.info("=" * 60)

    # Load or build sample
    if sample is None:
        sample = build_sample()

    n_total = len(sample)
    if max_galaxies is not None:
        n_total = min(n_total, start_idx + max_galaxies)

    logger.info(
        f"Processing galaxies {start_idx} to {n_total - 1} ({n_total - start_idx} total)"
    )

    # Load existing results if resuming
    results_path = config.RESULTS_DIR / "warp_measurements.csv"
    if results_path.exists() and start_idx > 0:
        existing = pd.read_csv(results_path)
        all_results = existing.to_dict("records")
        logger.info(f"Loaded {len(all_results)} existing results")
    else:
        all_results = []

    # Process galaxies
    n_success = 0
    n_error = 0
    n_warped = 0
    t_start = time.time()

    for idx in range(start_idx, n_total):
        row = sample.iloc[idx]

        result = process_single_galaxy(row)
        result["sample_index"] = idx
        all_results.append(result)

        if result.get("status") == "success":
            n_success += 1
            if result.get("is_warped", False):
                n_warped += 1
        else:
            n_error += 1

        # Progress logging
        n_done = idx - start_idx + 1
        if n_done % 10 == 0:
            elapsed = time.time() - t_start
            rate = n_done / elapsed if elapsed > 0 else 0
            eta = (n_total - start_idx - n_done) / rate if rate > 0 else 0
            logger.info(
                f"Progress: {n_done}/{n_total - start_idx} "
                f"({n_done / (n_total - start_idx) * 100:.0f}%) | "
                f"Success: {n_success} | Warped: {n_warped} | "
                f"Rate: {rate:.1f}/s | ETA: {eta / 60:.0f} min"
            )

        # Checkpoint
        if n_done % checkpoint_every == 0:
            _save_results(all_results, results_path)
            check_temp_storage()

        # Rate limiting (be kind to the Legacy Survey server)
        time.sleep(0.5)

    # Final save
    _save_results(all_results, results_path)
    cleanup_temp_files()

    elapsed_total = time.time() - t_start
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info(
        f"Processed: {n_success + n_error} galaxies in {elapsed_total / 60:.1f} min"
    )
    logger.info(f"Success: {n_success}, Errors: {n_error}")
    logger.info(
        f"Warped: {n_warped}/{n_success} = {n_warped / max(n_success, 1) * 100:.1f}%"
    )
    logger.info(f"Results saved to {results_path}")
    logger.info("=" * 60)

    return pd.DataFrame(all_results)


def _save_results(results_list, path):
    """Save results list to CSV, handling nested dicts/lists."""
    df = pd.DataFrame(results_list)

    # Convert list columns to strings for CSV storage
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda x: json.dumps(x) if isinstance(x, (list, dict)) else x
            )

    df.to_csv(path, index=False)
    logger.debug(f"Saved {len(df)} results to {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Galaxy Warp Measurement Pipeline")
    parser.add_argument(
        "--validate", action="store_true", help="Run validation on synthetic data"
    )
    parser.add_argument(
        "--measure", action="store_true", help="Run measurement pipeline"
    )
    parser.add_argument("--max", type=int, default=None, help="Max galaxies to process")
    parser.add_argument("--start", type=int, default=0, help="Starting index")

    args = parser.parse_args()

    if args.validate:
        run_validation()

    if args.measure:
        run_measurement_pipeline(max_galaxies=args.max, start_idx=args.start)
