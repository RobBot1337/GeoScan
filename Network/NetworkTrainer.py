import os
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_squared_error

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

TRAIN_CSV = "../Data/train_data.csv"
VAL_CSV = "../Data/val_data.csv"
TEST_CSV = "../Data/test_data.csv"
MODEL_SAVE_PATH = "../best_model.pth"

NUM_EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 1e-5
NUM_WORKERS = 2


class TileDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        score = torch.tensor(row["target_score"], dtype=torch.float32)
        return img, score


train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def get_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 1)
    )
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for imgs, scores in loader:
        imgs = imgs.to(device)
        scores = scores.to(device).unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, scores)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for imgs, scores in loader:
            imgs = imgs.to(device)
            scores = scores.to(device).unsqueeze(1)
            outputs = model(imgs)
            loss = criterion(outputs, scores)
            total_loss += loss.item() * imgs.size(0)
            all_preds.extend(outputs.cpu().numpy().flatten())
            all_targets.extend(scores.cpu().numpy().flatten())

    avg_loss = total_loss / len(loader.dataset)
    srocc, _ = spearmanr(all_targets, all_preds)
    plcc, _ = pearsonr(all_targets, all_preds)
    return avg_loss, srocc, plcc


def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)

    train_dataset = TileDataset(train_df, transform=train_transform)
    val_dataset = TileDataset(val_df, transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model = get_model()

    if os.path.exists(MODEL_SAVE_PATH):
        print(f"Загружаем существующие веса из {MODEL_SAVE_PATH} для дообучения...")
        model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    else:
        print("Старых весов не найдено. Начинаем обучение с нуля.")

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")

    for epoch in range(NUM_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, srocc, plcc = evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch + 1:02d}/{NUM_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"SROCC: {srocc:.4f} | "
              f"PLCC: {plcc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  -> Модель сохранена (val_loss: {val_loss:.4f})")

    print("Обучение завершено.")
    return model


def evaluate_on_test():
    if not os.path.exists(MODEL_SAVE_PATH):
        print(f"Файл {MODEL_SAVE_PATH} не найден. Сначала обучи модель.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_csv(TEST_CSV)
    test_dataset = TileDataset(test_df, transform=eval_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model = get_model().to(device)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    model.eval()

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for imgs, scores in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            all_preds.extend(outputs.cpu().numpy().flatten())
            all_targets.extend(scores.numpy().flatten())

    mse = mean_squared_error(all_targets, all_preds)
    srocc, _ = spearmanr(all_targets, all_preds)
    plcc, _ = pearsonr(all_targets, all_preds)

    print("\n===== Результаты на Test =====")
    print(f"MSE:   {mse:.4f}")
    print(f"SROCC: {srocc:.4f}")
    print(f"PLCC:  {plcc:.4f}")


if __name__ == "__main__":
    train_model()
    evaluate_on_test()