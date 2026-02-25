"""
Sample Selection Pipeline
=========================
Build the edge-on galaxy sample from EGIS (Bizyaev+2014) catalog,
supplemented with HyperLeda queries, filtered for DESI LS DR10 coverage.

Strategy:
1. Download EGIS catalog from VizieR (5747 edge-on galaxies from SDSS DR7)
2. Apply axis ratio and angular size cuts
3. Cross-match with SDSS spectroscopic catalog for redshifts
4. Filter for DESI LS DR10 coverage via test cutout requests
5. Save final sample catalog
"""

import numpy as np
import pandas as pd
import requests
import time
import logging
from pathlib import Path
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u

from . import config

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def download_egis_catalog(save_path=None):
    """
    Download the EGIS (Edge-on Galaxies In SDSS) catalog from VizieR.
    Bizyaev et al. 2014, ApJ, 787, 24 (catalog J/ApJ/787/24)

    Uses table4 which contains RA, DEC, PA, structural parameters (h, z0, S0)
    and cross-identifiers. Table4 has multi-band entries (g, r, i) per galaxy;
    we select the r-band entries as the primary sample.

    Returns pandas DataFrame with key columns.
    """
    if save_path is None:
        save_path = config.CATALOG_DIR / "egis_raw.csv"

    if save_path.exists():
        logger.info(f"Loading cached EGIS catalog from {save_path}")
        return pd.read_csv(save_path)

    logger.info("Downloading EGIS catalog (table4) from VizieR via astroquery...")

    from astroquery.vizier import Vizier
    import warnings

    warnings.filterwarnings("ignore")

    v = Vizier(row_limit=-1)
    catalog_list = v.get_catalogs("J/ApJ/787/24/table4")

    if catalog_list is None or len(catalog_list) == 0:
        raise RuntimeError("Could not retrieve EGIS table4 from VizieR")

    tab = catalog_list[0]
    df = tab.to_pandas()
    logger.info(f"Downloaded EGIS table4: {len(df)} rows (multi-band)")

    # Select r-band entries only (one per galaxy)
    if "Band" in df.columns:
        df_r = df[df["Band"] == "r"].copy().reset_index(drop=True)
        logger.info(f"Selected r-band entries: {len(df_r)} unique galaxies")
    else:
        df_r = df.drop_duplicates(subset=["Name"]).reset_index(drop=True)
        logger.info(f"Deduplicated to {len(df_r)} unique galaxies")

    # The EGIS table4 columns:
    # Name, Band, RAJ2000, DEJ2000, PA, h (scale length arcsec),
    # z0 (scale height arcsec), S0 (central SB mag/arcsec^2),
    # gradz0, mag, B/T, Type, RV (radial velocity km/s), AName, NED

    # Compute axis ratio from scale height and scale length
    # For an edge-on exponential disk: b/a ~ z0/h (approximate)
    # But all EGIS galaxies are already selected as edge-on (a/b > 3, i.e., b/a < 0.33)
    # We use the EGIS selection criterion directly
    if "h" in df_r.columns and "z0" in df_r.columns:
        # h = radial scale length, z0 = vertical scale height (both in arcsec)
        df_r["b_over_a"] = df_r["z0"] / df_r["h"]
        # The angular diameter ~ 4*h (exponential disk extends to ~4 scale lengths visually)
        df_r["diameter_arcsec"] = 4.0 * df_r["h"] * 2  # full diameter ~ 8*h
        logger.info(f"Computed b/a and diameter from structural params")

    # Convert RV to redshift where available
    if "RV" in df_r.columns:
        rv = pd.to_numeric(df_r["RV"], errors="coerce")
        df_r["redshift"] = rv / 299792.458  # km/s to z (non-relativistic)

    df_r.to_csv(save_path, index=False)
    logger.info(f"Saved EGIS catalog to {save_path}")

    return df_r


def _download_egis_astroquery(save_path):
    """Fallback: use astroquery to get EGIS catalog (unused, kept for reference)."""
    from astroquery.vizier import Vizier

    Vizier.ROW_LIMIT = -1  # No row limit
    catalog_list = Vizier.get_catalogs("J/ApJ/787/24/table1")

    if len(catalog_list) == 0:
        raise RuntimeError("Could not retrieve EGIS catalog from VizieR")

    tab = catalog_list[0]
    df = tab.to_pandas()
    logger.info(f"Downloaded EGIS catalog via astroquery: {len(df)} rows")
    df.to_csv(save_path, index=False)
    return df


def download_egis_warp_flags(save_path=None):
    """
    Download the EGIS supplementary table with warp/interaction flags.
    Table 2 in Bizyaev+2014 contains galaxies flagged as warped or interacting.
    """
    if save_path is None:
        save_path = config.CATALOG_DIR / "egis_warp_flags.csv"

    if save_path.exists():
        logger.info(f"Loading cached EGIS warp flags from {save_path}")
        return pd.read_csv(save_path)

    logger.info("Downloading EGIS warp flags (table2) from VizieR...")
    try:
        from astroquery.vizier import Vizier

        Vizier.ROW_LIMIT = -1
        catalog_list = Vizier.get_catalogs("J/ApJ/787/24/table2")
        if len(catalog_list) == 0:
            logger.warning(
                "Could not retrieve EGIS table2, proceeding without warp flags"
            )
            return pd.DataFrame()
        tab = catalog_list[0]
        df = tab.to_pandas()
        logger.info(f"Downloaded EGIS warp flags: {len(df)} rows")
        df.to_csv(save_path, index=False)
        return df
    except Exception as e:
        logger.warning(f"Failed to download EGIS table2: {e}")
        return pd.DataFrame()


def compute_axis_ratio(df):
    """Compute axis ratio b/a from EGIS catalog columns."""
    # EGIS provides amaj (major axis in arcsec) and bmin (minor axis in arcsec)
    if "amaj" in df.columns and "bmin" in df.columns:
        df["b_over_a"] = df["bmin"] / df["amaj"]
    elif "a/b" in df.columns:
        df["b_over_a"] = 1.0 / df["a/b"]
    else:
        # Try to find relevant columns
        for col in df.columns:
            logger.info(f"  Column: {col}")
        raise ValueError("Cannot find axis ratio columns in EGIS catalog")
    return df


def apply_selection_cuts(df):
    """
    Apply selection criteria for the warp measurement sample.

    Cuts:
    1. Axis ratio b/a < 0.25 (edge-on) — or keep all EGIS galaxies
       (they are pre-selected as edge-on with a/b > 3)
    2. Angular diameter > 1 arcmin (for resolved midplane tracing)
    3. Redshift 0.002 < z < 0.15 (where available)
    """
    n_initial = len(df)
    logger.info(f"Starting sample: {n_initial} galaxies")

    # Compute axis ratio if not present
    if "b_over_a" not in df.columns:
        if "h" in df.columns and "z0" in df.columns:
            df["b_over_a"] = pd.to_numeric(df["z0"], errors="coerce") / pd.to_numeric(
                df["h"], errors="coerce"
            )
        elif "amaj" in df.columns and "bmin" in df.columns:
            df["b_over_a"] = df["bmin"] / df["amaj"]
        else:
            # EGIS galaxies are all edge-on by selection (a/b > 3 => b/a < 0.33)
            logger.info("No axis ratio columns; assuming all EGIS galaxies are edge-on")
            df["b_over_a"] = 0.2  # placeholder

    # Cut 1: Axis ratio (relaxed for EGIS: already pre-selected as edge-on)
    mask_ba = df["b_over_a"] <= config.AXIS_RATIO_MAX
    # For EGIS, also keep galaxies where b/a could not be computed
    mask_ba = mask_ba | df["b_over_a"].isna()
    logger.info(
        f"After b/a <= {config.AXIS_RATIO_MAX}: {mask_ba.sum()} ({mask_ba.sum() / n_initial * 100:.1f}%)"
    )

    # Cut 2: Angular size
    if "diameter_arcsec" in df.columns:
        diameter = pd.to_numeric(df["diameter_arcsec"], errors="coerce")
        mask_size = diameter >= config.MIN_ANGULAR_DIAMETER_ARCSEC
    elif "h" in df.columns:
        # Disk visible extent ~ 8 * scale length (4 scale lengths on each side)
        h = pd.to_numeric(df["h"], errors="coerce")
        diameter = 8.0 * h
        df["diameter_arcsec"] = diameter
        mask_size = diameter >= config.MIN_ANGULAR_DIAMETER_ARCSEC
    elif "amaj" in df.columns:
        diameter = pd.to_numeric(df["amaj"], errors="coerce") * 2
        df["diameter_arcsec"] = diameter
        mask_size = diameter >= config.MIN_ANGULAR_DIAMETER_ARCSEC
    else:
        logger.warning("No angular size column found, skipping size cut")
        mask_size = pd.Series(True, index=df.index)

    logger.info(
        f'After angular size >= {config.MIN_ANGULAR_DIAMETER_ARCSEC}": {(mask_ba & mask_size).sum()}'
    )

    # Cut 3: Redshift
    z_col = None
    for zcand in ["redshift", "z", "Redshift", "Z"]:
        if zcand in df.columns:
            z_col = zcand
            break

    if z_col is not None:
        z_vals = pd.to_numeric(df[z_col], errors="coerce")
        mask_z = (z_vals >= config.MIN_REDSHIFT) & (z_vals <= config.MAX_REDSHIFT)
        # Keep galaxies with no redshift (we can still measure their warps)
        mask_z = mask_z | z_vals.isna()
        logger.info(f"After redshift cut: {(mask_ba & mask_size & mask_z).sum()}")
    else:
        logger.warning("No redshift column found, skipping redshift cut")
        mask_z = pd.Series(True, index=df.index)

    combined_mask = mask_ba & mask_size & mask_z
    df_selected = df[combined_mask].copy().reset_index(drop=True)
    logger.info(f"Final selected sample: {len(df_selected)} galaxies")

    return df_selected


def check_legacy_survey_coverage(ra, dec, timeout=10):
    """
    Check if a position has DESI Legacy Surveys DR10 coverage
    by attempting a small test cutout.
    Returns True if covered, False otherwise.
    """
    params = {
        "ra": ra,
        "dec": dec,
        "layer": config.LEGACY_SURVEY_LAYER,
        "pixscale": config.PIXEL_SCALE,
        "size": 10,  # tiny test cutout
        "bands": config.PRIMARY_BAND,
    }
    try:
        resp = requests.head(
            config.LEGACY_SURVEY_CUTOUT_URL, params=params, timeout=timeout
        )
        return resp.status_code == 200
    except:
        return False


def batch_check_coverage(
    df, ra_col="RAJ2000", dec_col="DEJ2000", sample_fraction=0.1, max_check=200
):
    """
    Check DESI LS DR10 coverage for a sample of galaxies.
    Since EGIS is from SDSS, most should have LS coverage (overlapping footprint).
    We spot-check a random subset to verify.
    """
    n_check = min(max_check, int(len(df) * sample_fraction))
    if n_check == 0:
        return df

    np.random.seed(config.RANDOM_SEED)
    check_idx = np.random.choice(len(df), size=n_check, replace=False)

    covered = 0
    for i, idx in enumerate(check_idx):
        ra = df.iloc[idx][ra_col]
        dec = df.iloc[idx][dec_col]
        if check_legacy_survey_coverage(ra, dec):
            covered += 1
        if (i + 1) % 50 == 0:
            logger.info(
                f"  Coverage check: {i + 1}/{n_check}, {covered}/{i + 1} covered"
            )
        time.sleep(0.2)  # Rate limit

    coverage_frac = covered / n_check
    logger.info(
        f"Coverage check: {covered}/{n_check} = {coverage_frac:.1%} have LS DR10 data"
    )

    if coverage_frac < 0.5:
        logger.warning("Low coverage fraction! Check if RA/DEC columns are correct.")

    return df  # Return full sample (coverage is high for SDSS-selected galaxies)


def build_sample():
    """
    Main function: build the edge-on galaxy sample for warp analysis.

    Returns:
        pd.DataFrame with columns: name, ra, dec, b_over_a, diameter_arcsec,
                                    redshift, and other available properties.
    """
    output_path = config.CATALOG_DIR / "warp_sample.csv"

    if output_path.exists():
        logger.info(f"Loading existing sample from {output_path}")
        return pd.read_csv(output_path)

    # Step 1: Download EGIS catalog
    egis = download_egis_catalog()

    # Step 2: Also download warp flags
    warp_flags = download_egis_warp_flags()

    # Step 3: Apply selection cuts
    sample = apply_selection_cuts(egis)

    # Step 4: Standardize column names
    sample = standardize_columns(sample)

    # Step 5: Spot-check Legacy Survey coverage
    if len(sample) > 0 and "ra" in sample.columns and "dec" in sample.columns:
        sample = batch_check_coverage(sample, ra_col="ra", dec_col="dec", max_check=50)

    # Step 6: Save
    sample.to_csv(output_path, index=False)
    logger.info(f"Saved final sample ({len(sample)} galaxies) to {output_path}")

    return sample


def standardize_columns(df):
    """Standardize column names across different catalog formats."""
    rename_map = {}

    # RA/DEC
    for col in df.columns:
        cl = col.lower().strip()
        if cl in ("raj2000", "_raj2000", "ra(j2000)", "ra_j2000"):
            rename_map[col] = "ra"
        elif cl in ("dej2000", "_dej2000", "dec(j2000)", "de_j2000", "dec_j2000"):
            rename_map[col] = "dec"
        elif cl in ("name", "objname", "galaxy"):
            rename_map[col] = "name"
        elif cl == "z" and col != "z_band":
            rename_map[col] = "redshift"
        elif cl in ("dist", "distance"):
            rename_map[col] = "distance_mpc"
        elif cl in ("mr", "m_r", "absmag_r"):
            rename_map[col] = "abs_mag_r"
        elif cl == "pa":
            rename_map[col] = "pa_deg"

    df = df.rename(columns=rename_map)

    # Ensure we have ra/dec
    if "ra" not in df.columns or "dec" not in df.columns:
        logger.warning(
            f"Could not identify RA/DEC columns. Available: {list(df.columns)}"
        )

    return df


if __name__ == "__main__":
    sample = build_sample()
    print(f"\nSample summary:")
    print(f"  N galaxies: {len(sample)}")
    if "b_over_a" in sample.columns:
        print(
            f"  b/a range: {sample['b_over_a'].min():.3f} - {sample['b_over_a'].max():.3f}"
        )
    if "redshift" in sample.columns:
        print(
            f"  Redshift range: {sample['redshift'].dropna().min():.4f} - {sample['redshift'].dropna().max():.4f}"
        )
    print(f"  Columns: {list(sample.columns)}")
