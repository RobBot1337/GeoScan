import os
import numpy as np
import cv2
from Config import OUTPUT_DIR, ZOOM


def classify_tile(path):
    img = cv2.imread(path)
    if img is None:
        return {"valid": False, "reason": "unreadable"}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    ew = 5

    edges = [gray[:ew], gray[-ew:], gray[:, :ew], gray[:, -ew:]]
    dark_ratio = np.mean([np.mean(e < 10) for e in edges])
    has_black = bool(dark_ratio > 0.15)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    std = float(gray.std())

    edges_canny = cv2.Canny(gray.astype(np.uint8), 50, 150)
    edge_density = float(edges_canny.mean() / 255.0)

    b = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    r = img[:, :, 2].astype(np.float32)
    green_idx = float(((g - r) / (g + r + 1)).mean())

    lines = cv2.HoughLinesP(
        edges_canny, 1, np.pi / 180, threshold=50,
        minLineLength=40, maxLineGap=5
    )
    oblique = False
    if lines is not None:
        angles = []
        for l in lines:
            x1, y1, x2, y2 = l[0]
            a = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
            angles.append(min(a, 180 - a))
        if angles:
            med = float(np.median(angles))
            oblique = bool(med > 25)

    score = 1.0
    if has_black:
        score -= 0.4
    if lap_var < 50:
        score -= 0.2
    if edge_density < 0.02:
        score -= 0.1
    if green_idx < 0.0:
        score -= 0.1
    if oblique:
        score -= 0.2
    score = max(0.0, min(1.0, score))

    return {
        "valid": True,
        "has_black": has_black,
        "sharpness": lap_var,
        "contrast": std,
        "edge_density": edge_density,
        "green_idx": green_idx,
        "oblique_suspect": oblique,
        "score": round(score, 3),
    }


def build_csv(sources=None, zoom=None, out_path=None):
    sources = sources or ["google", "esri", "esri_season"]
    zoom = zoom if zoom is not None else ZOOM
    out_path = out_path or os.path.join(OUTPUT_DIR, "tile_quality.csv")

    rows = []
    for source in sources:
        base = os.path.join(OUTPUT_DIR, source, str(zoom))
        if not os.path.isdir(base):
            continue
        for x in os.listdir(base):
            xdir = os.path.join(base, x)
            if not os.path.isdir(xdir):
                continue
            for f in os.listdir(xdir):
                if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                path = os.path.join(xdir, f)
                info = classify_tile(path)
                info.update({
                    "source": source,
                    "x": x,
                    "y": f.rsplit(".", 1)[0],
                })
                rows.append(info)

    if not rows:
        return out_path

    keys = ["source", "x", "y", "valid", "has_black", "sharpness",
            "contrast", "edge_density", "green_idx",
            "oblique_suspect", "score", "reason"]

    with open(out_path, "w", encoding="utf-8") as fp:
        fp.write(",".join(keys) + "\n")
        for r in rows:
            fp.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    return out_path


def load_scores(csv_path=None):
    csv_path = csv_path or os.path.join(OUTPUT_DIR, "tile_quality.csv")
    if not os.path.exists(csv_path):
        return {}
    out = {}
    with open(csv_path, encoding="utf-8") as fp:
        header = fp.readline().strip().split(",")
        idx = {k: i for i, k in enumerate(header)}
        for line in fp:
            parts = line.strip().split(",")
            if len(parts) < len(header):
                continue
            if parts[idx["valid"]] != "True":
                continue
            key = (parts[idx["source"]], parts[idx["x"]], parts[idx["y"]])
            out[key] = {
                "score": float(parts[idx["score"]]),
                "has_black": parts[idx["has_black"]] == "True",
                "oblique_suspect": parts[idx["oblique_suspect"]] == "True",
                "sharpness": float(parts[idx["sharpness"]]),
            }
    return out


def main():
    out = build_csv()
    print(f"CSV: {out}")


if __name__ == "__main__":
    main()