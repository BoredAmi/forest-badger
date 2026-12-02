"""ROS-free forest inventory: DTM, breast-height slicing, stem clustering, DBH fitting, evaluation.

Takes an (N, 3) point cloud in metres (z up) from any source: a simulated LIO map, a public
TLS/MLS dataset, or a D435 reconstruction.
"""

from .fitting import CircleFit, fit_circle_ransac, fit_circle_kasa, fit_circle_geometric, arc_coverage_deg
from .ground import Dtm, build_dtm
from .pipeline import InventoryConfig, Stem, estimate_stem_noise, run_inventory
from .evaluation import match_stems, inventory_metrics

__all__ = [
    "CircleFit",
    "fit_circle_ransac",
    "fit_circle_kasa",
    "fit_circle_geometric",
    "arc_coverage_deg",
    "Dtm",
    "build_dtm",
    "InventoryConfig",
    "Stem",
    "run_inventory",
    "estimate_stem_noise",
    "match_stems",
    "inventory_metrics",
]
