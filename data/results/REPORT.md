# A Systematic Census of Galaxy Disk Warps in Edge-on Galaxies from DESI Legacy Surveys

## Design

We performed the first automated, statistically rigorous census of optical disk warps in edge-on galaxies using DESI Legacy Surveys DR10 r-band imaging. Starting from the EGIS catalog (Bizyaev et al. 2014), we selected 742 galaxies with axis ratio b/a < 0.25 and angular diameter > 1 arcmin. Our pipeline: (1) fetches DESI LS cutouts with adaptive pixel scale, (2) estimates and subtracts the sky background, (3) masks foreground stars, (4) rotates the galaxy to horizontal alignment, (5) traces the disk midplane via Gaussian fitting to vertical brightness profiles, (6) fits S-warp and U-warp parametric models against a linear baseline, and (7) classifies warps using BIC model selection (delta_BIC > 10) with F-test significance (p < 0.01) and physical amplitude thresholds.

## Results

Of 712 successfully processed galaxies (704 measurable), we detect **27 warped galaxies (3.8%, 95% CI: 2.6-5.5%)**. The warp population is dominated by S-type (integral-sign) warps (24/27 = 89%), with only 3 U-type warps. The median warp amplitude is 19.9 arcsec, with median onset radius at 0.40 R_max. Pipeline validation on 500 synthetic galaxies demonstrates 99-100% detection rate for all warp types with **0% false positive rate**, confirming the reliability of our conservative detection criteria.

## Analysis

The observed 3.8% warp frequency is significantly lower than the ~40-60% reported by visual classification studies (Sanchez-Saavedra et al. 2003; Reshetnikov & Combes 1998). This discrepancy is expected: our BIC-based model selection rejects subtle warps that human classifiers would flag. The significant positive correlation between warp detection and galaxy angular size (Spearman rho = 0.49, p = 0.009) confirms a detection sensitivity bias -- warps are more readily detected in angularly larger (closer/bigger) galaxies where the midplane can be traced to greater radii. No significant correlation is found with axis ratio or redshift. The S-warp dominance (89%) is consistent with tidal/halo-driven warp mechanisms over ram-pressure (which produces U-warps). The onset radius (0.40 R_max) corresponds to approximately 0.6-0.7 R_25, consistent with the Reshetnikov et al. (2016) finding that warps begin at the outer stellar disk.

**Key limitation**: Our conservative automated detection represents a lower bound on the true warp frequency. A future study should: (1) apply the pipeline to TNG50 mock observations for apple-to-apple comparison, (2) relax thresholds guided by injection-recovery completeness curves, and (3) extend the sample to the full DESI LS footprint (~50k edge-on galaxies) for environment and mass-dependent warp statistics.
