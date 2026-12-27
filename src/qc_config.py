"""
Shared Quality Control (QC) configuration used across training preprocessing,
single-patch inference, and live WSI analysis so thresholds remain consistent.
"""

from __future__ import annotations

# Minimum fraction of non-glass tissue pixels required to treat a patch/tile as viable tissue.
MIN_TISSUE_RATIO: float = 0.20

# Maximum allowed fraction of near-white background pixels (R, G, B > 220).
MAX_WHITE_RATIO: float = 0.80

# Minimum variance of the discrete 2D Laplacian on grayscale image for acceptable focus.
# Matches the threshold used during CAMELYON16 training dataset curation.
MIN_LAPLACIAN_VARIANCE: float = 20.0
