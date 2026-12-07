import os
import rasterio
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

nn_mosaic_path = "final_mosaic_blended.png"
capranov_mosaic_path = "composite_smooth.png"

fig, axes = plt.subplots(1, 2, figsize=(24, 8))


if os.path.exists(capranov_mosaic_path):
    cp_img = mpimg.imread(capranov_mosaic_path)
    axes[0].imshow(cp_img)
    axes[0].set_title("Ручной")
else:
    axes[0].text(0.5, 0.5, "Файл не найден\nЗапусти NeuralMosaicBuilder.py", ha='center', va='center')
    axes[0].set_title("Ручной")
axes[1].axis("off")

if os.path.exists(nn_mosaic_path):
    nn_img = mpimg.imread(nn_mosaic_path)
    axes[1].imshow(nn_img)
    axes[1].set_title("Нейросеть")
else:
    axes[1].text(0.5, 0.5, "Файл не найден\nЗапусти NeuralMosaicBuilder.py", ha='center', va='center')
    axes[1].set_title("Нейросеть")
axes[1].axis("off")

plt.tight_layout()
plt.savefig("all_mosaics_comparison.png", dpi=100)
plt.show()