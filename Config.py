import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "SatelliteFiles")

ZOOM = 14

LAT_MIN, LAT_MAX = 55.91, 55.97
LON_MIN, LON_MAX = 37.47, 37.55

SEASON = "summer"

SOURCE_NAMES = ["google", "esri", "esri_season"]

SEASON_MONTHS = {
    "winter": (12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
}