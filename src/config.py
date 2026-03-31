"""config — All constants, thresholds, and path configuration for the reconstruction pipeline."""

from pathlib import Path

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FRAGMENT_FILES: list[str] = [
    "NAR_ST_43B_FR_15_F_01_R_01.ply",  # 16 K
    "NAR_ST_43B_FR_13_F_01_R_01.ply",  # 61 K
    "NAR_ST_43B_FR_14_F_01_R_01.ply",  # 65 K
    "NAR_ST_43B_FR_12_F_01_R_01.ply",  # 155 K
    "NAR_ST_43B_FR_16_F_01_R_01.ply",  # 196 K
    "NAR_ST_43B_FR_10_F_01_R_01.ply",  # 3.9 M  (downsample)
    "NAR_ST_43B_FR_02_F_01_R_01.ply",  # 12.9 M (downsample)
]

MAX_POINTS = 40_000          # target size per fragment after downsampling
VOXEL_SIZE = 0.8             # initial voxel size (mm); auto-adjusted if needed
NORMAL_RADIUS_MULT = 3.0     # normal estimation radius = VOXEL_SIZE * mult
FPFH_RADIUS_MULT = 10.0      # FPFH search radius = VOXEL_SIZE * mult
RANSAC_DISTANCE_MULT = 2.0   # inlier distance = VOXEL_SIZE * mult
ICP_DISTANCE_MULT = 1.5      # ICP max correspondence = VOXEL_SIZE * mult
MIN_MATCH_FITNESS = 0.05     # minimum RANSAC fitness to accept a pair

FLAT_FRACTION = 0.25         # bottom 25% curvature → candidate break face
DBSCAN_EPS_MULT = 6.0        # DBSCAN eps = VOXEL_SIZE * mult
DBSCAN_MIN_SAMPLES = 10

COLOR_BLUE_THRESH  = dict(r=(0.0, 0.4), g=(0.0, 0.4), b=(0.6, 1.0))
COLOR_GREEN_THRESH = dict(r=(0.0, 0.4), g=(0.6, 1.0), b=(0.0, 0.4))
COLOR_RED_THRESH   = dict(r=(0.6, 1.0), g=(0.0, 0.4), b=(0.0, 0.4))
