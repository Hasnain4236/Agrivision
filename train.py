#!/usr/bin/env python3
"""
AgriVision - Complete Training Pipeline
========================================
Extracts datasets, prepares YOLO format, trains YOLOv11-Nano,
and exports for mobile deployment.

Usage:
    python train.py                    # Full pipeline (extract + train + export)
    python train.py --skip-extract     # Skip extraction if already done
    python train.py --export-only      # Only export existing best model
"""
import os
import sys
import csv
import io
import shutil
import random
import zipfile
import yaml
from pathlib import Path
from collections import Counter

# ============================================
# CONFIGURATION
# ============================================
PROJECT_ROOT = Path(__file__).parent
DATASET_DIR = PROJECT_ROOT / "dataset"
PREPARED_DIR = PROJECT_ROOT / "data" / "yolo_dataset"  # Fresh clean dataset

ARCHIVE_ZIP = DATASET_DIR / "archive.zip"
PLANTDOC_ZIP = DATASET_DIR / "PlantDoc.v1-resize-416x416.tensorflow.zip"

TRAIN_SPLIT = 0.85
VAL_SPLIT = 0.15
RANDOM_SEED = 42

# ============================================
# UNIFIED CLASS MAP
# ============================================
# archive.zip (PlantVillage for Object Detection) has 38 classes
# We use ALL of them as-is since the labels are already in YOLO format.
PLANTVILLAGE_CLASSES = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry___Powdery_mildew',
    'Cherry___healthy',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn___Common_rust',
    'Corn___Northern_Leaf_Blight',
    'Corn___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot',
    'Peach___healthy',
    'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Raspberry___healthy',
    'Soybean___healthy',
    'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch',
    'Strawberry___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy',
]

# Map PlantDoc CSV class names → PlantVillage class index
# Only map classes that have a clear match
PLANTDOC_TO_PV_INDEX = {
    'Apple Scab Leaf':              0,   # Apple___Apple_scab
    'Apple rust leaf':              2,   # Apple___Cedar_apple_rust
    'Apple leaf':                   3,   # Apple___healthy
    'Blueberry leaf':               4,   # Blueberry___healthy
    'Cherry leaf':                  6,   # Cherry___healthy
    'Corn Gray leaf spot':          7,   # Corn___Cercospora_leaf_spot
    'Corn rust leaf':               8,   # Corn___Common_rust
    'Corn leaf blight':             9,   # Corn___Northern_Leaf_Blight
    'grape leaf black rot':         11,  # Grape___Black_rot
    'grape leaf':                   14,  # Grape___healthy
    'Peach leaf':                   17,  # Peach___healthy
    'Bell_pepper leaf spot':        18,  # Pepper,_bell___Bacterial_spot
    'Bell_pepper leaf':             19,  # Pepper,_bell___healthy
    'Potato leaf early blight':     20,  # Potato___Early_blight
    'Potato leaf late blight':      21,  # Potato___Late_blight
    'Potato leaf':                  22,  # Potato___healthy
    'Raspberry leaf':               23,  # Raspberry___healthy
    'Soyabean leaf':                24,  # Soybean___healthy
    'Soybean leaf':                 24,  # Soybean___healthy (alternate spelling)
    'Squash Powdery mildew leaf':   25,  # Squash___Powdery_mildew
    'Strawberry leaf':              27,  # Strawberry___healthy
    'Tomato leaf bacterial spot':   28,  # Tomato___Bacterial_spot
    'Tomato Early blight leaf':     29,  # Tomato___Early_blight
    'Tomato leaf late blight':      30,  # Tomato___Late_blight
    'Tomato mold leaf':             31,  # Tomato___Leaf_Mold
    'Tomato Septoria leaf spot':    32,  # Tomato___Septoria_leaf_spot
    'Tomato two spotted spider mites leaf': 33,  # Tomato___Spider_mites
    'Tomato leaf yellow virus':     35,  # Tomato___Yellow_Leaf_Curl_Virus
    'Tomato leaf mosaic virus':     36,  # Tomato___Tomato_mosaic_virus
    'Tomato leaf':                  37,  # Tomato___healthy
}


def log(msg):
    print(f"  {msg}")


def extract_plantvillage():
    """Extract archive.zip (PlantVillage for Object Detection) and create train/val split."""
    print("\n" + "=" * 60)
    print("📦 STEP 1: Extracting PlantVillage Object Detection Dataset")
    print("=" * 60)

    if not ARCHIVE_ZIP.exists():
        print(f"❌ {ARCHIVE_ZIP} not found! Skipping.")
        return 0

    # Create output dirs
    for split in ['train', 'val']:
        (PREPARED_DIR / 'images' / split).mkdir(parents=True, exist_ok=True)
        (PREPARED_DIR / 'labels' / split).mkdir(parents=True, exist_ok=True)

    # Skip if already extracted
    existing_train = len(list((PREPARED_DIR / 'images' / 'train').glob('APAS_*')))
    if existing_train > 50000:
        log(f"⏩ PlantVillage already extracted ({existing_train} files). Skipping.")
        return existing_train

    count = 0
    with zipfile.ZipFile(ARCHIVE_ZIP, 'r') as z:
        # Get all image and label pairs
        all_names = z.namelist()
        images = sorted([n for n in all_names if '/images/' in n and n.lower().endswith(('.jpg', '.jpeg', '.png'))])
        label_set = set(n for n in all_names if '/labels/' in n and n.endswith('.txt'))

        log(f"Found {len(images)} images, {len(label_set)} labels")

        # Pair images with labels
        pairs = []
        for img_path in images:
            img_name = img_path.split('/')[-1]
            stem = os.path.splitext(img_name)[0]
            # Labels are at: .../labels/<stem>.txt
            label_path = img_path.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
            if label_path in label_set:
                pairs.append((img_path, label_path, img_name, stem))

        log(f"Matched {len(pairs)} image-label pairs")

        # Shuffle and split
        random.seed(RANDOM_SEED)
        random.shuffle(pairs)
        split_idx = int(len(pairs) * TRAIN_SPLIT)
        train_pairs = pairs[:split_idx]
        val_pairs = pairs[split_idx:]

        log(f"Split: {len(train_pairs)} train / {len(val_pairs)} val")

        for split_name, split_pairs in [('train', train_pairs), ('val', val_pairs)]:
            for img_zip_path, lbl_zip_path, img_name, stem in split_pairs:
                # Sanitize filename (replace spaces/special chars)
                safe_name = img_name.replace(' ', '_').replace('(', '').replace(')', '')
                safe_stem = stem.replace(' ', '_').replace('(', '').replace(')', '')

                # Extract image
                img_dest = PREPARED_DIR / 'images' / split_name / safe_name
                with z.open(img_zip_path) as src, open(img_dest, 'wb') as dst:
                    dst.write(src.read())

                # Extract label (keep as-is, already YOLO format)
                lbl_dest = PREPARED_DIR / 'labels' / split_name / f"{safe_stem}.txt"
                with z.open(lbl_zip_path) as src, open(lbl_dest, 'wb') as dst:
                    dst.write(src.read())

                count += 1
                if count % 5000 == 0:
                    log(f"  Extracted {count} pairs...")

    log(f"✅ PlantVillage: {count} image-label pairs extracted")
    return count


def extract_plantdoc():
    """Extract PlantDoc dataset, convert CSV annotations to YOLO format."""
    print("\n" + "=" * 60)
    print("📦 STEP 2: Extracting PlantDoc Dataset (CSV → YOLO)")
    print("=" * 60)

    if not PLANTDOC_ZIP.exists():
        print(f"❌ {PLANTDOC_ZIP} not found! Skipping.")
        return 0

    count = 0
    skipped_classes = Counter()

    with zipfile.ZipFile(PLANTDOC_ZIP, 'r') as z:
        for csv_split, dest_split in [('train', 'train'), ('test', 'val')]:
            csv_path = f"{csv_split}/_annotations.csv"
            try:
                csv_content = z.read(csv_path).decode()
            except KeyError:
                log(f"⚠️ {csv_path} not found, skipping {csv_split}")
                continue

            reader = csv.DictReader(io.StringIO(csv_content))

            # Group annotations by filename
            annotations = {}
            for row in reader:
                fname = row['filename']
                if fname not in annotations:
                    annotations[fname] = []
                annotations[fname].append(row)

            for fname, rows in annotations.items():
                # Check if we can map at least one class
                yolo_lines = []
                for row in rows:
                    cls_name = row['class']
                    if cls_name in PLANTDOC_TO_PV_INDEX:
                        cls_id = PLANTDOC_TO_PV_INDEX[cls_name]
                        w = int(row['width'])
                        h = int(row['height'])
                        xmin = int(row['xmin'])
                        ymin = int(row['ymin'])
                        xmax = int(row['xmax'])
                        ymax = int(row['ymax'])

                        # Convert to YOLO format (normalized center x, y, w, h)
                        x_center = ((xmin + xmax) / 2) / w
                        y_center = ((ymin + ymax) / 2) / h
                        box_w = (xmax - xmin) / w
                        box_h = (ymax - ymin) / h

                        # Clamp
                        x_center = max(0, min(1, x_center))
                        y_center = max(0, min(1, y_center))
                        box_w = max(0.001, min(1, box_w))
                        box_h = max(0.001, min(1, box_h))

                        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
                    else:
                        skipped_classes[cls_name] += 1

                if not yolo_lines:
                    continue

                # Extract image
                img_zip_path = f"{csv_split}/{fname}"
                safe_name = f"plantdoc_{fname.replace('%20', '_').replace(' ', '_')}"
                safe_stem = os.path.splitext(safe_name)[0]
                # Truncate long filenames to avoid OS errors
                ext = os.path.splitext(safe_name)[1]
                if len(safe_name) > 150:
                    import hashlib
                    name_hash = hashlib.md5(safe_name.encode()).hexdigest()[:12]
                    safe_name = safe_stem[:100] + f"_{name_hash}{ext}"
                    safe_stem = os.path.splitext(safe_name)[0]

                try:
                    img_data = z.read(img_zip_path)
                except KeyError:
                    continue

                img_dest = PREPARED_DIR / 'images' / dest_split / safe_name
                with open(img_dest, 'wb') as f:
                    f.write(img_data)

                lbl_dest = PREPARED_DIR / 'labels' / dest_split / f"{safe_stem}.txt"
                with open(lbl_dest, 'w') as f:
                    f.write('\n'.join(yolo_lines) + '\n')

                count += 1

    if skipped_classes:
        log(f"⚠️ Skipped unmapped PlantDoc classes: {dict(skipped_classes)}")

    log(f"✅ PlantDoc: {count} images converted to YOLO format")
    return count


def create_data_yaml():
    """Create the data.yaml config file for YOLO training."""
    print("\n" + "=" * 60)
    print("📝 STEP 3: Creating data.yaml")
    print("=" * 60)

    config = {
        'path': str(PREPARED_DIR.resolve()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(PLANTVILLAGE_CLASSES),
        'names': {i: name for i, name in enumerate(PLANTVILLAGE_CLASSES)}
    }

    yaml_path = PREPARED_DIR / 'data.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    # Print summary
    train_imgs = len(list((PREPARED_DIR / 'images' / 'train').glob('*')))
    val_imgs = len(list((PREPARED_DIR / 'images' / 'val').glob('*')))
    train_lbls = len(list((PREPARED_DIR / 'labels' / 'train').glob('*.txt')))
    val_lbls = len(list((PREPARED_DIR / 'labels' / 'val').glob('*.txt')))

    print(f"\n  📊 Dataset Summary:")
    print(f"     Train: {train_imgs} images, {train_lbls} labels")
    print(f"     Val:   {val_imgs} images, {val_lbls} labels")
    print(f"     Classes: {len(PLANTVILLAGE_CLASSES)}")
    print(f"     Config: {yaml_path}")

    return yaml_path


def train_model(data_yaml: Path):
    """Train YOLOv11-Nano with field-optimized settings."""
    print("\n" + "=" * 60)
    print("🚀 STEP 4: Training YOLOv11-Nano")
    print("=" * 60)

    from ultralytics import YOLO

    # Use yolo11n.pt from project root if exists, otherwise download
    base_model = PROJECT_ROOT / "yolo11n.pt"
    if base_model.exists():
        log(f"Using local base model: {base_model}")
        model = YOLO(str(base_model))
    else:
        log("Downloading yolo11n.pt...")
        model = YOLO('yolo11n.pt')

    # Detect device
    device = 'cpu'
    try:
        import torch
        if torch.cuda.is_available():
            device = '0'
            log(f"🖥️  GPU detected: {torch.cuda.get_device_name(0)}")
        else:
            log("⚠️  No GPU detected — training on CPU (will be slower)")
    except ImportError:
        log("⚠️  PyTorch CUDA not available — training on CPU")

    # Adjust batch size for CPU
    batch_size = 32 if device != 'cpu' else 8

    log(f"Device: {device}, Batch size: {batch_size}")
    print()

    # TRAIN WITH FIELD-READY SETTINGS
    results = model.train(
        data=str(data_yaml),
        epochs=100,                # High epochs — early stopping will handle it
        patience=20,               # Stop if no improvement for 20 epochs
        batch=batch_size,
        imgsz=640,                 # Standard YOLO input size

        # --- THE SECRET SAUCE AUGMENTATIONS ---
        mosaic=1.0,                # VITAL: Stitches 4 images. Teaches context.
        mixup=0.1,                 # Blends two images. Helps with overlapping leaves.
        hsv_h=0.015,               # Color shifts (different camera sensors)
        hsv_s=0.7,                 # Saturation shifts (sun intensity)
        hsv_v=0.4,                 # Brightness shifts (shadows/clouds)
        degrees=10.0,              # Rotation (farmers don't hold phones perfect)
        translate=0.1,             # Shifts image slightly
        scale=0.5,                 # Zooms in/out (distance from leaf)
        fliplr=0.5,               # Horizontal flip

        # --- OPTIMIZATION ---
        optimizer='AdamW',         # Best optimizer for vision tasks
        lr0=0.001,                 # Initial learning rate

        # --- TRAINING MANAGEMENT ---
        project=str(PROJECT_ROOT / "models" / "runs"),
        name='agri_field_master',
        save=True,
        save_period=10,            # Checkpoint every 10 epochs
        plots=True,                # Generate training plots
        verbose=True,
        workers=4 if device != 'cpu' else 2,
        device=device,
    )

    print("\n✅ Training complete!")
    return model, results


def export_for_mobile(model):
    """Export the best model for Android (TFLite INT8 quantized)."""
    print("\n" + "=" * 60)
    print("📱 STEP 5: Exporting for Android (TFLite INT8)")
    print("=" * 60)

    try:
        export_path = model.export(format='tflite', int8=True)
        log(f"✅ TFLite model exported: {export_path}")
        log("   INT8 quantized — optimized for mobile NPU/GPU")
    except Exception as e:
        log(f"⚠️ TFLite INT8 export failed: {e}")
        log("   Trying ONNX export as fallback...")
        try:
            export_path = model.export(format='onnx', dynamic=True, simplify=True)
            log(f"✅ ONNX model exported: {export_path}")
        except Exception as e2:
            log(f"❌ ONNX export also failed: {e2}")
            export_path = None

    return export_path


def validate_model(model, data_yaml: Path):
    """Run validation and print metrics."""
    print("\n" + "=" * 60)
    print("📊 STEP 6: Validation Results")
    print("=" * 60)

    metrics = model.val(data=str(data_yaml))

    print(f"\n  mAP@50:      {metrics.box.map50:.4f}")
    print(f"  mAP@50-95:   {metrics.box.map:.4f}")
    print(f"  Precision:    {metrics.box.mp:.4f}")
    print(f"  Recall:       {metrics.box.mr:.4f}")

    if metrics.box.map50 >= 0.70:
        print(f"\n  🎯 PASS — mAP@50 = {metrics.box.map50:.2%} (≥ 70% target)")
    else:
        print(f"\n  ⚠️  Below target — mAP@50 = {metrics.box.map50:.2%} (< 70%)")
        print("     Consider: more epochs, larger model, or more data")

    return metrics


# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AgriVision Complete Training Pipeline")
    parser.add_argument('--skip-extract', action='store_true', help='Skip dataset extraction')
    parser.add_argument('--export-only', action='store_true', help='Only export existing best model')
    parser.add_argument('--epochs', type=int, default=None, help='Override epochs')
    args = parser.parse_args()

    print("🌱" + "=" * 58 + "🌱")
    print("   AgriVision — Plant Disease Detection Training Pipeline")
    print("🌱" + "=" * 58 + "🌱")

    if args.export_only:
        from ultralytics import YOLO
        best_pt = PROJECT_ROOT / "models" / "runs" / "agri_field_master" / "weights" / "best.pt"
        if not best_pt.exists():
            # Try to find any best.pt
            candidates = list((PROJECT_ROOT / "models" / "runs").rglob("best.pt"))
            if candidates:
                best_pt = candidates[-1]  # Latest
            else:
                print("❌ No trained model found! Train first.")
                sys.exit(1)
        print(f"📦 Loading: {best_pt}")
        model = YOLO(str(best_pt))
        export_for_mobile(model)
        sys.exit(0)

    # --- Full Pipeline ---
    if not args.skip_extract:
        pv_count = extract_plantvillage()
        pd_count = extract_plantdoc()
        total = pv_count + pd_count
        if total == 0:
            print("\n❌ No data extracted! Check dataset/ folder for zip files.")
            sys.exit(1)
        print(f"\n📊 Total: {total} images prepared")

    data_yaml = create_data_yaml()
    model, results = train_model(data_yaml)
    validate_model(model, data_yaml)
    export_for_mobile(model)

    print("\n" + "=" * 60)
    print("🎉 ALL DONE!")
    print("=" * 60)
    print(f"  Best weights: models/runs/agri_field_master/weights/best.pt")
    print(f"  Mobile model: models/runs/agri_field_master/weights/best_saved_model/")
    print(f"  Data config:  {data_yaml}")
    print("=" * 60)
