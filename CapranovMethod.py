import os
import math
import numpy as np
import cv2
from PIL import Image
from Config import OUTPUT_DIR, ZOOM, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, SOURCE_NAMES
from TileClassifier import load_scores

TILE_SIZE = 256
CLOUD_THRESHOLD = 160
BLUR_SIGMA = 15


def lat_lon_to_tile(lat, lon, zoom):
    n = 2 ** zoom
    return (int((lon + 180) / 360 * n),
            int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n))


def get_tile_range(lat_min, lat_max, lon_min, lon_max, zoom):
    x1, y1 = lat_lon_to_tile(lat_max, lon_min, zoom)
    x2, y2 = lat_lon_to_tile(lat_min, lon_max, zoom)
    return [(x, y) for x in range(min(x1, x2), max(x1, x2) + 1)
            for y in range(min(y1, y2), max(y1, y2) + 1)]


def blend_mosaics_smoothly(source_names, tile_list, output_name="composite_smooth.png"):
    scores = load_scores()

    xs = sorted(set(x for x, y in tile_list))
    ys = sorted(set(y for x, y in tile_list))
    width = len(xs) * TILE_SIZE
    height = len(ys) * TILE_SIZE

    result_img = np.zeros((3, height, width), dtype=np.float32)
    total_weight = np.zeros((height, width), dtype=np.float32)

    print("Сборка ручной мозаики...")

    for name in source_names:
        source_dir = f"{OUTPUT_DIR}/{name}/{ZOOM}"
        if not os.path.isdir(source_dir):
            continue

        print(f"  Обработка источника: {name}")

        for x, y in tile_list:
            path = f"{source_dir}/{x}/{y}.jpg"
            if not os.path.exists(path):
                continue

            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
            img = img.transpose(2, 0, 1)

            x_idx = xs.index(x)
            y_idx = ys.index(y)
            px = x_idx * TILE_SIZE
            py = y_idx * TILE_SIZE

            gray = img.mean(axis=0)
            cloud_mask = np.clip((gray - CLOUD_THRESHOLD) / (255.0 - CLOUD_THRESHOLD), 0, 1)
            valid_mask = (gray > 5).astype(np.float32)

            weight = (1.0 - cloud_mask) * valid_mask

            key = (name, str(x), str(y))
            score = scores.get(key, {}).get("score", 1.0)
            weight *= score

            result_img[:, py:py + TILE_SIZE, px:px + TILE_SIZE] += img * weight
            total_weight[py:py + TILE_SIZE, px:px + TILE_SIZE] += weight

    print("Размытие весов...")
    total_weight = cv2.GaussianBlur(total_weight, (0, 0), sigmaX=BLUR_SIGMA)
    total_weight = np.maximum(total_weight, 1e-5)

    for c in range(3):
        result_img[c] /= total_weight

    result_img = np.clip(result_img, 0, 255).astype(np.uint8)

    final_bgr = cv2.cvtColor(result_img.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)

    output_path = os.path.join(OUTPUT_DIR, output_name)
    cv2.imwrite(output_path, final_bgr)
    print(f"Готово! Ручная склейка сохранена в {output_path}")


if __name__ == "__main__":
    tile_list = get_tile_range(LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, ZOOM)
    blend_mosaics_smoothly(SOURCE_NAMES, tile_list, output_name="composite_smooth.png")