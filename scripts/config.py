from pathlib import Path
import numpy as np

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

BASE = DATA_DIR / "01_raw" / "20261116"

ANNOTATED_DIR = BASE / "Vidéos annotées"

INVENTORY_DIR = DATA_DIR / "02_inventory"

# Group A videos
VIDEO_IDS = [1, 4, 6, 8, 10, 12]

# ROI configuration
# Format: x_min, x_max, y_min, y_max

ROI_CONFIG = {
    1:  (0.16, 0.84, 0.01, 0.59),
    4:  (0.16, 0.84, 0.01, 0.72),
    6:  (0.16, 0.84, 0.01, 0.72),
    8:  (0.16, 0.84, 0.01, 0.82),
    10: (0.16, 0.84, 0.01, 0.72),
    12: (0.16, 0.84, 0.01, 0.72)
}

# HSV thresholds
LOWER_GREEN = np.array([35, 30, 15])
UPPER_GREEN = np.array([85, 255, 255])

# Morphological operations
CLOSING_SIZE = 5
OPENING_SIZE = 5

# Noise removal
MIN_REGION_AREA = 50
MIN_COMPONENT_AREA = 30

# Annotation detection
MIN_GREEN_PIXELS = 100

# Synchronization
SSIM_THRESHOLD = 0.98

# Frame sampling
FRAME_STEP = 5


def get_roi_coordinates(frame, video_id):

    height, width = frame.shape[:2]

    x_min, x_max, y_min, y_max = (
        ROI_CONFIG[video_id]
    )

    return (
        int(width * x_min),
        int(width * x_max),
        int(height * y_min),
        int(height * y_max)
    )