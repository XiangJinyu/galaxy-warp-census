"""
Galaxy Warp Project - Configuration
====================================
A systematic census of galaxy warps in edge-on galaxies using DESI Legacy Surveys,
with comparison to IllustrisTNG TNG50 cosmological simulations.

Storage-optimized: streaming processing mode (~10 GB total budget).
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CATALOG_DIR = DATA_DIR / "catalogs"
RESULTS_DIR = DATA_DIR / "results"
FIGURES_DIR = DATA_DIR / "figures"
TEMP_DIR = DATA_DIR / "temp"

# Ensure directories exist
for d in [CATALOG_DIR, RESULTS_DIR, FIGURES_DIR, TEMP_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---- Sample Selection ----
AXIS_RATIO_MAX = 0.25  # b/a threshold for edge-on (i > ~75 deg)
MIN_ANGULAR_DIAMETER_ARCSEC = 60.0  # 1 arcmin minimum for resolved midplane tracing
MIN_REDSHIFT = 0.002  # Exclude very nearby (MW satellites)
MAX_REDSHIFT = 0.15  # Focus on well-resolved systems

# ---- DESI Legacy Surveys ----
LEGACY_SURVEY_CUTOUT_URL = "https://www.legacysurvey.org/viewer/fits-cutout"
LEGACY_SURVEY_JPEG_URL = "https://www.legacysurvey.org/viewer/jpeg-cutout"
LEGACY_SURVEY_LAYER = "ls-dr10"
PIXEL_SCALE = 0.262  # arcsec/pixel
PRIMARY_BAND = "r"
SECONDARY_BAND = "z"
CUTOUT_MAX_PIX = 512

# ---- Warp Measurement ----
MIDPLANE_BIN_WIDTH_PIX = 3  # Radial bin width for vertical profiles
MIN_SNR_PER_BIN = 3.0  # Minimum S/N to include radial bin
WARP_DETECT_THRESH_ARCSEC = 1.0  # Min midplane deviation to classify as warped
SMOOTHING_KERNEL_PIX = 2  # Gaussian sigma for midplane smoothing
DISK_MASK_SIGMA = 3.0  # Vertical extent (in sigma) for disk mask
MIN_RADIAL_BINS = 10  # Min number of valid radial bins for measurement

# ---- TNG50 ----
TNG_BASE_URL = "http://www.tng-project.org/api/"
TNG_SIMULATION = "TNG50-1"
TNG_SNAPSHOT = 99  # z = 0
TNG_MIN_STELLAR_MASS_MSUN = 1e9
TNG_MIN_KAPPA_ROT = 0.5

# ---- Statistics ----
N_BOOTSTRAP = 1000
RANDOM_SEED = 42

# ---- Storage Management ----
MAX_TEMP_SIZE_GB = 3.0
CLEANUP_AFTER_MEASUREMENT = True
