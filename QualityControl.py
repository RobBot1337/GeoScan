import os
import numpy as np
from PIL import Image, ImageFilter
from Config import OUTPUT_DIR, ZOOM
from TileClassifier import load_scores


def detect_black_edges(tile_img, threshold=10, edge_width=5, dark_ratio_thresh=0.15):
    arr = np.array(tile_img)
    h, w = arr.shape[:2]
    ew = min(edge_width, h // 2, w // 2)

    edges = [
        arr[:ew, :, :],
        arr[-ew:, :, :],
        arr[:, :ew, :],
        arr[:, -ew:, :],
    ]

    total_dark = 0
    total_pixels = 0
    for e in edges:
        dark = np.all(e < threshold, axis=2)
        total_dark += np.sum(dark)
        total_pixels += dark.size

    if total_pixels == 0:
        return False
    return (total_dark / total_pixels) > dark_ratio_thresh


def detect_color_anomaly(tile_img, blue_mean_thresh=220, std_thresh=2):
    arr = np.array(tile_img).astype(np.float32)
    blue_mean = arr[:, :, 2].mean()
    overall_std = arr.std()

    if blue_mean > blue_mean_thresh:
        return True
    if overall_std < std_thresh:
        return True
    return False


def fill_black_edges_alpha(base_tile, donor_tile, threshold=10, edge_blur=0):
    base_arr = np.array(base_tile, dtype=np.uint8)
    donor_arr = np.array(donor_tile, dtype=np.uint8)

    black_mask = np.all(base_arr < threshold, axis=2)
    alpha = np.where(black_mask, 0, 255).astype(np.uint8)

    if edge_blur > 0:
        alpha_img = Image.fromarray(alpha, mode="L")
        alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(radius=edge_blur))
        alpha = np.array(alpha_img)

    a = alpha.astype(np.float32) / 255.0
    a = np.expand_dims(a, axis=2)

    filled = (base_arr.astype(np.float32) * a +
              donor_arr.astype(np.float32) * (1.0 - a))
    filled = np.clip(filled, 0, 255).astype(np.uint8)

    return Image.fromarray(filled)


def main():
    source_name = "esri"
    donor_name = "google"

    source_dir = f"{OUTPUT_DIR}/{source_name}/{ZOOM}"
    donor_dir = f"{OUTPUT_DIR}/{donor_name}/{ZOOM}"

    if not os.path.exists(source_dir):
        print(f"Ошибка: нет папки {source_dir}.")
        return

    scores = load_scores()

    stats = {
        "total": 0,
        "black_edges": 0,
        "color_anomaly": 0,
        "oblique_skip": 0,
        "fixed": 0,
        "skipped_no_donor": 0,
    }

    for x in os.listdir(source_dir):
        x_path = os.path.join(source_dir, x)
        if not os.path.isdir(x_path):
            continue

        for y_file in os.listdir(x_path):
            if not y_file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            stats["total"] += 1
            source_file = os.path.join(x_path, y_file)
            donor_file = os.path.join(donor_dir, x, y_file)

            if not os.path.exists(donor_file):
                stats["skipped_no_donor"] += 1
                continue

            try:
                img_source = Image.open(source_file).convert("RGB")
                img_donor = Image.open(donor_file).convert("RGB")
            except Exception as e:
                print(f"[Ошибка чтения] {x}/{y_file}: {e}")
                continue

            key = (source_name, x, y_file.rsplit(".", 1)[0])
            info = scores.get(key, {})

            if info.get("oblique_suspect"):
                stats["oblique_skip"] += 1
                print(f"[SKIP oblique] {x}/{y_file}")
                continue

            has_black = info.get("has_black") or detect_black_edges(img_source)
            has_anomaly = detect_color_anomaly(img_source)

            if has_black:
                stats["black_edges"] += 1
                fixed_img = fill_black_edges_alpha(
                    img_source, img_donor, threshold=10, edge_blur=1,
                )
                fixed_img.save(source_file, quality=95)
                stats["fixed"] += 1
                print(f"[FIX] {x}/{y_file}  (black_edges)")
            elif has_anomaly:
                stats["color_anomaly"] += 1
                print(f"[WARN] {x}/{y_file}  (color_anomaly) — пропущен")

    print("\n===== Итог =====")
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()