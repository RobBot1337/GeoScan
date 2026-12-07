OUTPUT_DIR = "satellite_tiles"
ZOOM = 14

LAT_MIN, LAT_MAX = 55.60, 55.86
LON_MIN, LON_MAX = 37.30, 38.05

SEASON = "summer"

SOURCE_NAMES = ["google", "esri", "esri_season"]

SEASON_MONTHS = {
    "winter": (12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
}