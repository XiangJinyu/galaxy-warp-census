"""
DESI Legacy Surveys Image Fetcher
===================================
Download FITS cutouts from DESI Legacy Surveys DR10 in streaming mode.
Each image is downloaded, measured, and optionally deleted to conserve storage.
"""

import numpy as np
import requests
import time
import logging
from pathlib import Path
from io import BytesIO
from astropy.io import fits
from astropy.wcs import WCS

from . import config

logger = logging.getLogger(__name__)


def compute_cutout_params(diameter_arcsec, padding_factor=1.5):
    """
    Compute cutout size and pixel scale for a galaxy of given angular diameter.

    For large galaxies that exceed 512 pixels at native pixel scale,
    we increase the pixel scale to fit the galaxy in the 512-pixel cutout.

    Args:
        diameter_arcsec: Galaxy major axis diameter in arcsec
        padding_factor: Extra padding around galaxy (1.5 = 50% padding each side)

    Returns:
        (size_pix, pixel_scale): Cutout size in pixels and pixel scale in arcsec/pix
    """
    size_arcsec = diameter_arcsec * padding_factor
    native_size_pix = int(np.ceil(size_arcsec / config.PIXEL_SCALE))

    if native_size_pix <= config.CUTOUT_MAX_PIX:
        # Galaxy fits at native resolution
        size_pix = native_size_pix + (native_size_pix % 2)
        return max(size_pix, 64), config.PIXEL_SCALE
    else:
        # Need coarser pixel scale to fit in 512 pixels
        pixel_scale = size_arcsec / config.CUTOUT_MAX_PIX
        # Round up to nearest 0.1 arcsec
        pixel_scale = np.ceil(pixel_scale * 10) / 10.0
        return config.CUTOUT_MAX_PIX, pixel_scale


def fetch_fits_cutout(
    ra,
    dec,
    size_pix=256,
    bands="r",
    layer=None,
    save_path=None,
    max_retries=3,
    pixel_scale=None,
):
    """
    Download a FITS cutout from DESI Legacy Surveys.

    Args:
        ra, dec: Sky coordinates (degrees)
        size_pix: Cutout size in pixels
        bands: Band string (e.g., "r", "rz", "grz")
        layer: Survey layer (default: config.LEGACY_SURVEY_LAYER)
        save_path: Optional path to save FITS file
        max_retries: Number of retry attempts

    Returns:
        astropy.io.fits.HDUList or None if failed
    """
    if layer is None:
        layer = config.LEGACY_SURVEY_LAYER

    if pixel_scale is None:
        pixel_scale = config.PIXEL_SCALE

    params = {
        "ra": f"{ra:.6f}",
        "dec": f"{dec:.6f}",
        "layer": layer,
        "pixscale": pixel_scale,
        "size": min(size_pix, config.CUTOUT_MAX_PIX),
        "bands": bands,
    }

    for attempt in range(max_retries):
        try:
            resp = requests.get(
                config.LEGACY_SURVEY_CUTOUT_URL, params=params, timeout=60
            )

            if resp.status_code == 200:
                hdul = fits.open(BytesIO(resp.content))

                if save_path is not None:
                    hdul.writeto(save_path, overwrite=True)
                    logger.debug(f"Saved FITS cutout to {save_path}")

                return hdul

            elif resp.status_code == 404:
                logger.warning(f"No coverage at RA={ra:.4f}, DEC={dec:.4f}")
                return None
            else:
                logger.warning(
                    f"HTTP {resp.status_code} for RA={ra:.4f}, DEC={dec:.4f}"
                )

        except requests.exceptions.Timeout:
            logger.warning(f"Timeout (attempt {attempt + 1}/{max_retries})")
        except Exception as e:
            logger.warning(
                f"Error fetching cutout: {e} (attempt {attempt + 1}/{max_retries})"
            )

        time.sleep(2**attempt)  # Exponential backoff

    return None


def fetch_galaxy_image(ra, dec, diameter_arcsec, band=None, padding_factor=1.5):
    """
    Fetch a FITS image of a galaxy, with appropriate cutout size.

    Args:
        ra, dec: Sky coordinates (degrees)
        diameter_arcsec: Galaxy major axis diameter in arcsec
        band: Photometric band (default: config.PRIMARY_BAND)
        padding_factor: Padding around galaxy

    Returns:
        dict with keys: 'data' (2D array), 'header', 'wcs', 'pixel_scale'
        or None if failed
    """
    if band is None:
        band = config.PRIMARY_BAND

    size_pix, pixel_scale = compute_cutout_params(diameter_arcsec, padding_factor)

    hdul = fetch_fits_cutout(
        ra, dec, size_pix=size_pix, bands=band, pixel_scale=pixel_scale
    )

    if hdul is None:
        return None

    try:
        # The Legacy Survey cutout returns a single-extension FITS
        # with the image in the primary HDU or first extension
        if len(hdul) > 1 and hdul[1].data is not None:
            data = hdul[1].data.astype(np.float64)
            header = hdul[1].header
        else:
            data = hdul[0].data.astype(np.float64)
            header = hdul[0].header

        # Handle 3D cubes (multiple bands stacked)
        if data.ndim == 3:
            # For single-band request, take the first slice
            data = data[0]

        try:
            wcs = WCS(header, naxis=2)
        except:
            wcs = None

        hdul.close()

        return {
            "data": data,
            "header": header,
            "wcs": wcs,
            "pixel_scale": pixel_scale,
            "ra": ra,
            "dec": dec,
            "band": band,
            "size_pix": size_pix,
        }

    except Exception as e:
        logger.error(f"Error parsing FITS data: {e}")
        hdul.close()
        return None


def cleanup_temp_files():
    """Remove all temporary FITS files to free storage."""
    temp_dir = config.TEMP_DIR
    removed = 0
    for f in temp_dir.glob("*.fits"):
        f.unlink()
        removed += 1
    if removed > 0:
        logger.info(f"Cleaned up {removed} temporary FITS files")


def check_temp_storage():
    """Check current temporary storage usage."""
    total_bytes = sum(
        f.stat().st_size for f in config.TEMP_DIR.glob("*") if f.is_file()
    )
    total_gb = total_bytes / (1024**3)
    if total_gb > config.MAX_TEMP_SIZE_GB:
        logger.warning(
            f"Temp storage {total_gb:.2f} GB exceeds limit {config.MAX_TEMP_SIZE_GB} GB"
        )
        cleanup_temp_files()
    return total_gb
