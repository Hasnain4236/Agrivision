#!/usr/bin/env python3
"""
Create a small synthetic PlantVillage-style dataset for demo/testing.
Uses numpy for fast image generation.
"""
import numpy as np
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

PLANTVILLAGE_CLASSES = {
    "Corn_(maize)___Common_rust_": (180, 100, 50),
    "Corn_(maize)___Northern_Leaf_Blight": (120, 140, 60),
    "Corn_(maize)___healthy": (60, 180, 60),
    "Potato___Early_blight": (160, 130, 80),
    "Potato___Late_blight": (90, 80, 50),
    "Potato___healthy": (80, 200, 80),
    "Tomato___Bacterial_spot": (200, 80, 60),
    "Tomato___Early_blight": (170, 120, 70),
    "Tomato___healthy": (50, 190, 50),
}

IMAGES_PER_CLASS = 20
IMG_SIZE = 64


def main():
    total = 0
    for folder_name, (r, g, b) in PLANTVILLAGE_CLASSES.items():
        class_dir = RAW_DIR / "PlantVillage" / folder_name
        class_dir.mkdir(parents=True, exist_ok=True)

        for i in range(IMAGES_PER_CLASS):
            arr = np.random.randint(-30, 31, (IMG_SIZE, IMG_SIZE, 3), dtype=np.int16)
            arr[:, :, 0] += r
            arr[:, :, 1] += g
            arr[:, :, 2] += b
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, "RGB")
            img.save(class_dir / f"img_{i:04d}.jpg", "JPEG")
            total += 1

        print(f"  {folder_name}: {IMAGES_PER_CLASS} images", flush=True)

    print(f"Total: {total} images in {len(PLANTVILLAGE_CLASSES)} classes", flush=True)


if __name__ == "__main__":
    main()
