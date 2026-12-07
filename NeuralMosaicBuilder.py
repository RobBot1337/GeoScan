import os
import math
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from Config import OUTPUT_DIR, ZOOM, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, SOURCE_NAMES

MODEL_PATH = "best_model.pth"
TILE_SIZE = 256
OUTPUT_MOSAIC = "final_mosaic_blended.jpg"
BLEND_OVERLAP = 32

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def get_model():
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 1)
    )
    return model


class InferenceDataset(Dataset):
    def __init__(self, paths, transform=None):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, path


def lat_lon_to_tile(lat, lon, zoom):
    n = 2 ** zoom
    return (int((lon + 180) / 360 * n),
            int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n))


def get_tile_range(lat_min, lat_max, lon_min, lon_max, zoom):
    x1, y1 = lat_lon_to_tile(lat_max, lon_min, zoom)
    x2, y2 = lat_lon_to_tile(lat_min, lon_max, zoom)
    return [(x, y) for x in range(min(x1, x2), max(x1, x2) + 1)
            for y in range(min(y1, y2), max(y1, y2) + 1)]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    model = get_model().to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("Модель успешно загружена.")
    else:
        print(f"ВНИМАНИЕ: Файл {MODEL_PATH} не найден! Будут случайные веса. Сначала обучи модель.")
    model.eval()

    tile_list = get_tile_range(LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, ZOOM)
    all_records = []

    for (x, y) in tile_list:
        for source in SOURCE_NAMES:
            path = os.path.join(OUTPUT_DIR, source, str(ZOOM), str(x), f"{y}.jpg")
            if os.path.exists(path):
                all_records.append({"source": source, "x": x, "y": y, "path": path})

    df = pd.DataFrame(all_records)
    print(f"Найдено тайлов для оценки: {len(df)}")

    if df.empty:
        print("Нет файлов для обработки. Проверь пути OUTPUT_DIR.")
        return

    dataset = InferenceDataset(df["path"].tolist(), transform=transform)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=2)

    all_scores = []
    with torch.no_grad():
        for i, (imgs, _) in enumerate(loader):
            imgs = imgs.to(device)
            outputs = model(imgs)
            scores = torch.clamp(outputs, 0.0, 1.0).cpu().numpy().flatten()
            all_scores.extend(scores)
            if i % 10 == 0:
                print(f"  Оценено {i * 64} тайлов...")

    df["score"] = all_scores

    df_best = df.sort_values("score", ascending=False).drop_duplicates(subset=["x", "y"], keep="first")
    print(f"\nВыбрано уникальных лучших тайлов: {len(df_best)}")

    xs = sorted(df_best["x"].unique())
    ys = sorted(df_best["y"].unique())
    width = len(xs) * TILE_SIZE
    height = len(ys) * TILE_SIZE

    mosaic = np.zeros((height, width, 3), dtype=np.float32)
    weight_map = np.zeros((height, width), dtype=np.float32)

    tile_weight = np.ones((TILE_SIZE, TILE_SIZE), dtype=np.float32)
    if BLEND_OVERLAP > 0:
        for i in range(BLEND_OVERLAP):
            alpha = i / BLEND_OVERLAP
            tile_weight[i, :] *= alpha
            tile_weight[-i - 1, :] *= alpha
            tile_weight[:, i] *= alpha
            tile_weight[:, -i - 1] *= alpha

    print("Сборка мозаики с размытием краев...")
    for _, row in df_best.iterrows():
        x_idx = xs.index(row["x"])
        y_idx = ys.index(row["y"])

        px = x_idx * TILE_SIZE
        py = y_idx * TILE_SIZE

        img = cv2.imread(row["path"])
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)

        for c in range(3):
            mosaic[py:py + TILE_SIZE, px:px + TILE_SIZE, c] += img[:, :, c] * tile_weight

        weight_map[py:py + TILE_SIZE, px:px + TILE_SIZE] += tile_weight

    weight_map[weight_map == 0] = 1.0
    for c in range(3):
        mosaic[:, :, c] /= weight_map

    final_img = np.clip(mosaic, 0, 255).astype(np.uint8)

    final_bgr = cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(OUTPUT_MOSAIC, final_bgr)
    print(f"Готово! Мозаика сохранена в {OUTPUT_MOSAIC}")


if __name__ == "__main__":
    main()