import os
import math
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from Config import OUTPUT_DIR, ZOOM, BASE_DIR
from scipy.stats import rankdata
import omnicloudmask

DATA_DIR = os.path.join(BASE_DIR, "Data")

def detect_black_edges(tile_img, threshold=10, edge_width=5, dark_ratio_thresh=0.15):
    arr = np.array(tile_img)
    h, w = arr.shape[:2]
    ew = min(edge_width, h // 2, w // 2)
    edges = [arr[:ew, :, :], arr[-ew:, :, :], arr[:, :ew], arr[:, -ew:]]
    total_dark = 0
    total_pixels = 0
    for e in edges:
        dark = np.all(e < threshold, axis=2)
        total_dark += np.sum(dark)
        total_pixels += dark.size
    if total_pixels == 0:
        return False, 0.0
    ratio = total_dark / total_pixels
    return ratio > dark_ratio_thresh, ratio


def detect_color_anomaly(tile_img, blue_mean_thresh=220, std_thresh=2):
    arr = np.array(tile_img).astype(np.float32)
    blue_mean = arr[:, :, 2].mean()
    overall_std = arr.std()
    is_anomaly = (blue_mean > blue_mean_thresh) or (overall_std < std_thresh)
    return is_anomaly, float(blue_mean), float(overall_std)


def compute_cv_metrics(path):
    img = cv2.imread(path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ew = 5
    edges = [gray[:ew], gray[-ew:], gray[:, :ew], gray[:, -ew:]]
    dark_ratio = float(np.mean([np.mean(e < 10) for e in edges]))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    std = float(gray.std())
    canny = cv2.Canny(gray.astype(np.uint8), 50, 150)
    edge_density = float(canny.mean() / 255.0)
    b = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    r = img[:, :, 2].astype(np.float32)
    green_idx = float(((g - r) / (g + r + 1)).mean())
    return {
        "dark_ratio": dark_ratio,
        "sharpness": lap_var,
        "contrast": std,
        "edge_density": edge_density,
        "green_idx": green_idx,
    }


def get_cloud_ratio(image_path):
    try:
        img = np.array(Image.open(image_path).convert("RGB"))
        img_chw = np.transpose(img, (2, 0, 1)).astype(np.float32)
        img_chw[2, :, :] = 0.0
        mask = omnicloudmask.predict_from_array(img_chw)
        cloud_pixels = np.sum(mask == 2)
        shadow_pixels = np.sum(mask == 3)
        total = mask.size
        return float((cloud_pixels + shadow_pixels) / total)
    except Exception as e:
        print(f"[OCM] Ошибка {image_path}: {e}")
        return 1.0


def collect_all_metrics(sources=None, zoom=None, output_csv="tile_training_data.csv"):
    sources = sources or ["google", "esri", "esri_season"]
    zoom = zoom if zoom is not None else ZOOM
    rows = []

    for source in sources:
        base_dir = os.path.join(OUTPUT_DIR, source, str(zoom))
        if not os.path.isdir(base_dir):
            continue
        print(f"Источник: {source}")

        for x in os.listdir(base_dir):
            x_dir = os.path.join(base_dir, x)
            if not os.path.isdir(x_dir):
                continue
            for f in os.listdir(x_dir):
                if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                path = os.path.join(x_dir, f)

                cv_m = compute_cv_metrics(path)
                if cv_m is None:
                    continue

                try:
                    pil_img = Image.open(path).convert("RGB")
                except Exception:
                    continue
                has_black, black_ratio = detect_black_edges(pil_img)
                has_anomaly, blue_mean, overall_std = detect_color_anomaly(pil_img)

                cloud_ratio = get_cloud_ratio(path)

                rows.append({
                    "source": source,
                    "x": x,
                    "y": f.rsplit(".", 1)[0],
                    "path": path,
                    "has_black": has_black,
                    "black_ratio": round(black_ratio, 4),
                    "has_anomaly": has_anomaly,
                    "blue_mean": round(blue_mean, 2),
                    "overall_std_pil": round(overall_std, 3),
                    "dark_ratio": round(cv_m["dark_ratio"], 4),
                    "sharpness": round(cv_m["sharpness"], 2),
                    "contrast": round(cv_m["contrast"], 3),
                    "edge_density": round(cv_m["edge_density"], 5),
                    "green_idx": round(cv_m["green_idx"], 4),
                    "cloud_ratio": round(cloud_ratio, 4),
                })

                if len(rows) % 100 == 0:
                    print(f"  {len(rows)} тайлов...")

    df = pd.DataFrame(rows)
    output_path = os.path.join(DATA_DIR, output_csv)
    df.to_csv(output_path, index=False)
    print(f"\nГотово: {output_path}, тайлов: {len(df)}")
    return df


def add_target_score(df):
    micro_bonus = (df["sharpness"] / 1000.0) + (df["contrast"] / 1000.0)

    raw_score = (
            1.0
            - df["black_ratio"] * 5.0
            - df["cloud_ratio"] * 3.0
            - df["has_anomaly"].astype(float) * 0.5
            - (df["blue_mean"] > 220).astype(float) * 0.3
            - np.clip((50 - df["sharpness"]) / 50, 0, 1) * 0.2
            - np.clip((0.02 - df["edge_density"]) / 0.02, 0, 1) * 0.1
            + micro_bonus
    )
    ranks = rankdata(raw_score, method="average")
    df["target_score"] = ((ranks - 1) / (len(ranks) - 1)).round(4)
    return df


def split_dataset(csv_path="tile_training_data.csv"):
    input_path = os.path.join(DATA_DIR, csv_path)
    df = pd.read_csv(input_path)
    total = len(df)

    n_val = math.floor(total * 0.15)
    n_test = math.floor(total * 0.15)
    n_train = total - n_val - n_test

    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)

    train_df = df_shuffled.iloc[:n_train]
    val_df = df_shuffled.iloc[n_train: n_train + n_val]
    test_df = df_shuffled.iloc[n_train + n_val:]

    train_path = os.path.join(DATA_DIR, "train_data.csv")
    val_path = os.path.join(DATA_DIR, "val_data.csv")
    test_path = os.path.join(DATA_DIR, "test_data.csv")

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("\n===== Разбиение датасета =====")
    print(f"Всего тайлов:     {total}")
    print(f"Train (~70%):     {len(train_df):5d}  -> {train_path}")
    print(f"Validation (15%): {len(val_df):5d}  -> {val_path}")
    print(f"Test (15%):       {len(test_df):5d}  -> {test_path}")

    print("\ntarget_score (train):")
    print(train_df["target_score"].describe())
    print("\ntarget_score (val):")
    print(val_df["target_score"].describe())
    print("\ntarget_score (test):")
    print(test_df["target_score"].describe())


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    df = collect_all_metrics()
    df = add_target_score(df)

    tile_csv_path = os.path.join(DATA_DIR, "tile_training_data.csv")
    df.to_csv(tile_csv_path, index=False)

    split_dataset()