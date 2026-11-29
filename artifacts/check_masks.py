
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

root = Path("datasets/metal_nut")

categories = ["bent", "color", "flip", "scratch"]

fig, axes = plt.subplots(2, 2, figsize=(12, 12))

for ax, category in zip(axes.flat, categories):

    image_path = sorted(
        (root / "test" / category).glob("*.png")
    )[0]

    mask_path = (
        root / "ground_truth" / category /
        f"{image_path.stem}_mask.png"
    )

    image = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L"))

    # Superposition du masque en rouge
    overlay = image.copy()
    overlay[mask > 0] = (
        0.5 * image[mask > 0] +
        0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    ax.imshow(overlay)
    ax.set_title(category)
    ax.axis("off")

plt.tight_layout()
plt.show()
