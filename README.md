# A Systematic Census of Optical Disk Warps in Edge-on Galaxies from DESI Legacy Surveys

An automated pipeline for detecting and characterising disk warps in edge-on galaxies using r-band imaging from the DESI Legacy Surveys DR10, with quantitative warp parameters measured via BIC model selection.

## Key Results

| Metric | Value |
|--------|-------|
| Sample | 742 edge-on galaxies from EGIS (Bizyaev+2014) |
| Measurable | 704 galaxies |
| **Warp frequency** | **3.8% (95% CI: 2.6-5.5%)** |
| S-warp / U-warp | 24 / 3 (89% S-type) |
| Amplitude (median) | 19.9 arcsec |
| Onset radius (median) | 0.40 R/R_max |
| Validation FP rate | 0% (500 synthetic galaxies) |
| Validation detection rate | 99-100% |

## Project Structure

```
galaxy_warp_project/
├── README.md
├── paper/
│   ├── paper.tex                         # Full MNRAS-format LaTeX source
│   ├── Galaxy_Warp_Census_DESI_LS.pdf    # Compiled paper
│   └── figures/                          # Publication-quality figures (PDF)
│       ├── fig1.pdf    # Midplane profile examples (S/U/linear)
│       ├── fig2.pdf    # Warp classification + frequency
│       ├── fig3.pdf    # Amplitude distribution
│       ├── fig4.pdf    # Onset radius distribution
│       ├── fig5.pdf    # Warp freq/amplitude vs galaxy extent
│       ├── fig6.pdf    # Warp vs redshift
│       ├── fig7.pdf    # Warp vs axis ratio
│       └── fig8.pdf    # Pipeline validation (3-panel)
├── src/
│   ├── config.py              # Configuration and parameters
│   ├── sample_selection.py    # EGIS catalog download + sample selection
│   ├── image_fetcher.py       # DESI LS cutout fetcher (streaming mode)
│   ├── warp_measure.py        # Core: midplane tracing + warp model fitting
│   ├── pipeline.py            # Main pipeline runner + validation
│   ├── statistics.py          # Statistical analysis (frequency, correlations, bootstrap)
│   └── visualization.py       # Publication figure generation
├── data/
│   ├── catalogs/
│   │   ├── egis_raw.csv       # EGIS catalog (5733 r-band entries)
│   │   └── warp_sample.csv    # Selected sample (742 galaxies)
│   ├── results/
│   │   ├── warp_measurements.csv    # Full measurement results (742 galaxies)
│   │   ├── validation_results.csv   # Synthetic galaxy validation (500 tests)
│   │   ├── analysis_results.json    # Statistical analysis output
│   │   ├── RESULTS.json             # Machine-readable key metrics
│   │   └── REPORT.md               # Science summary (400 words)
│   └── figures/                     # All figures (PDF + PNG)
└── notebooks/                       # (reserved for future analysis)
```

## Method

1. **Sample Selection**: Edge-on galaxies from EGIS with b/a < 0.25, angular diameter > 1 arcmin
2. **Image Acquisition**: DESI Legacy Surveys DR10 r-band cutouts via API (streaming mode, ~7 MB total)
3. **Midplane Tracing**: Gaussian fitting to vertical brightness profiles in radial bins
4. **Warp Model Fitting**: S-warp (integral-sign) and U-warp models vs linear baseline
5. **Classification**: BIC model selection (delta_BIC > 10) + F-test (p < 0.01) + physical amplitude threshold
6. **Validation**: 500 synthetic galaxies -- 0% false positive, 99-100% detection rate

## Quick Start

```bash
# Install dependencies
pip install astropy photutils astroquery scipy matplotlib pandas requests h5py scikit-learn

# Run validation on synthetic data
cd galaxy_warp_project
python -m src.pipeline --validate

# Run measurement pipeline (streams images from DESI LS, ~45 min for full sample)
python -m src.pipeline --measure --max 100  # first 100 galaxies
python -m src.pipeline --measure             # full sample (742 galaxies)
```

## Dependencies

- Python >= 3.10
- astropy >= 6.0
- photutils >= 1.10
- astroquery >= 0.4
- scipy >= 1.12
- numpy >= 1.26
- pandas >= 2.1
- matplotlib >= 3.8
- requests >= 2.31
- scikit-learn >= 1.4

## Data Sources

- **EGIS Catalog**: Bizyaev et al. 2014, ApJ, 787, 24 -- via VizieR (J/ApJ/787/24/table4)
- **Imaging**: DESI Legacy Imaging Surveys DR10 -- https://www.legacysurvey.org

## Citation

If you use this pipeline or results, please cite:

```
Author et al. (2026), "A Systematic Census of Optical Disk Warps in Edge-on
Galaxies from DESI Legacy Surveys", MNRAS (submitted)
```

## License

MIT
