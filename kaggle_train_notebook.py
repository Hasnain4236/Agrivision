#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║     🌱 AgriVision — Kaggle GPU Training Notebook 🌱            ║
║     YOLOv11-Nano Plant Disease Detection (38 Classes)          ║
╚══════════════════════════════════════════════════════════════════╝

KAGGLE SETUP INSTRUCTIONS:
═══════════════════════════
1. Go to https://www.kaggle.com → "New Notebook"
2. Settings → Accelerator → GPU T4 x2 (or P100)
3. Settings → Internet → ON
4. Upload datasets (already uploaded as):
   - "plantvillage"     → /kaggle/input/plantvillage/
   - "plantdoc-kaggle"  → /kaggle/input/plantdoc-kaggle/
5. Copy this ENTIRE script into a single Code cell
6. Click "Run All" — takes ~2-3 hours on T4 GPU
7. Download best.pt from the output when done

NOTE: Kaggle auto-extracts uploaded zips into folders.
      The script auto-detects both folder-based and zip-based datasets.

OUTPUT FILES (saved to /kaggle/working/):
- best.pt                    → Best model weights
- last.pt                    → Last epoch weights
- agri_field_master/         → Full training run (plots, metrics, etc.)
"""

# ============================================
# CELL 1: Install dependencies
# ============================================
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "ultralytics>=8.3.0", "pyyaml", "Pillow"])

print("✅ Dependencies installed")

# ============================================
# CELL 2: Imports & Configuration
# ============================================
import os
import csv
import io
import shutil
import random
import zipfile
import yaml
import hashlib
import glob
import time
from pathlib import Path
from collections import Counter

# ── AUTO-DETECT KAGGLE BASE PATHS ──
# Kaggle environments may mount datasets at /kaggle/input/ or /input/
# Detect which base path exists.
_base_candidates = [Path("/kaggle/input"), Path("/input")]
KAGGLE_INPUT = None
for _b in _base_candidates:
    if _b.exists():
        KAGGLE_INPUT = _b
        break
if KAGGLE_INPUT is None:
    KAGGLE_INPUT = Path("/kaggle/input")  # default fallback

_working_candidates = [Path("/kaggle/working"), Path("/working")]
KAGGLE_WORKING = None
for _w in _working_candidates:
    if _w.exists():
        KAGGLE_WORKING = _w
        break
if KAGGLE_WORKING is None:
    KAGGLE_WORKING = Path("/kaggle/working")

print(f"📂 Kaggle input root:   {KAGGLE_INPUT}")
print(f"📂 Kaggle working root: {KAGGLE_WORKING}")

# ── Discover /input/ structure ──
print(f"\n📋 Contents of {KAGGLE_INPUT}:")
if KAGGLE_INPUT.exists():
    for p in sorted(KAGGLE_INPUT.iterdir()):
        label = "📁" if p.is_dir() else "📄"
        print(f"   {label} {p.name}")
        if p.is_dir():
            for c in sorted(p.iterdir())[:8]:
                clabel = "📁" if c.is_dir() else "📄"
                print(f"      {clabel} {c.name}")
                if c.is_dir():
                    for cc in sorted(c.iterdir())[:5]:
                        cclabel = "📁" if cc.is_dir() else "📄"
                        print(f"         {cclabel} {cc.name}")

# ── PLANTVILLAGE DETECTION ──
# The archive.zip contains: PlantVillage_for_object_detection/Dataset/{images,labels,classes.yaml}
# Kaggle may place it at various paths depending on dataset name / user handle.
PLANTVILLAGE_DIR = None
ARCHIVE_ZIP = None

# Build candidate list from known patterns + dynamic discovery
_pv_candidates = [
    KAGGLE_INPUT / "plantvillage" / "PlantVillage_for_object_detection" / "Dataset",
    KAGGLE_INPUT / "plantvillage" / "Dataset",
    KAGGLE_INPUT / "plantvillage",
    KAGGLE_INPUT / "plant-village" / "PlantVillage_for_object_detection" / "Dataset",
    KAGGLE_INPUT / "plant-village" / "Dataset",
    KAGGLE_INPUT / "plant-village",
]

# Also search under /input/datasets/<any-user>/ (Kaggle personal datasets)
_datasets_dir = KAGGLE_INPUT / "datasets"
if _datasets_dir.exists():
    for user_dir in _datasets_dir.iterdir():
        if user_dir.is_dir():
            for ds_dir in user_dir.iterdir():
                if ds_dir.is_dir():
                    _pv_candidates.append(ds_dir / "PlantVillage_for_object_detection" / "Dataset")
                    _pv_candidates.append(ds_dir / "Dataset")
                    _pv_candidates.append(ds_dir)

# Deep scan: find any folder containing images/ + labels/ under KAGGLE_INPUT
# (catches arbitrary nesting)
for _candidate_root in KAGGLE_INPUT.rglob("images"):
    _parent = _candidate_root.parent
    if (_parent / "labels").exists():
        _pv_candidates.append(_parent)

for _p in _pv_candidates:
    if _p.exists() and (_p / "images").exists() and (_p / "labels").exists():
        # Verify it's actually PlantVillage (has APAS_ prefixed files or many images)
        _img_dir = _p / "images"
        _sample = list(_img_dir.iterdir())[:5]
        if len(list(_img_dir.iterdir())) > 100:  # PlantVillage has 54k+ images
            PLANTVILLAGE_DIR = _p
            break

# Fallback: check if archive.zip exists anywhere
if not PLANTVILLAGE_DIR:
    for _z in KAGGLE_INPUT.rglob("archive.zip"):
        ARCHIVE_ZIP = _z
        break

# ── PLANTDOC DETECTION ──
# PlantDoc has train/ and test/ folders with _annotations.csv + images
PLANTDOC_DIR = None
PLANTDOC_ZIP = None

_pd_candidates = [
    KAGGLE_INPUT / "plantdoc-kaggle",
    KAGGLE_INPUT / "plantdoc",
    KAGGLE_INPUT / "plant-doc",
]

# Also search under /input/datasets/<any-user>/
if _datasets_dir.exists():
    for user_dir in _datasets_dir.iterdir():
        if user_dir.is_dir():
            for ds_dir in user_dir.iterdir():
                if ds_dir.is_dir():
                    _pd_candidates.append(ds_dir)

# Deep scan: find any folder containing _annotations.csv
for _csv in KAGGLE_INPUT.rglob("_annotations.csv"):
    _pd_candidates.append(_csv.parent.parent)  # train/_annotations.csv → parent

for _p in _pd_candidates:
    if _p.exists() and ((_p / "train").exists() or any(_p.rglob("_annotations.csv"))):
        PLANTDOC_DIR = _p
        break

# Fallback: check for zip
if not PLANTDOC_DIR:
    for _z in KAGGLE_INPUT.rglob("*lantDoc*.zip"):
        PLANTDOC_ZIP = _z
        break
    for _z in KAGGLE_INPUT.rglob("*plantdoc*.zip"):
        PLANTDOC_ZIP = _z
        break

print(f"\n📦 PlantVillage folder: {PLANTVILLAGE_DIR}")
print(f"📦 PlantVillage zip:    {ARCHIVE_ZIP}")
print(f"📦 PlantDoc folder:     {PLANTDOC_DIR}")
print(f"📦 PlantDoc zip:        {PLANTDOC_ZIP}")

if not PLANTVILLAGE_DIR and not ARCHIVE_ZIP:
    print("\n❌ PlantVillage dataset not found!")
    print("   Make sure the 'plantvillage' dataset is attached to this notebook.")
    print("   Go to: Add Data → Search 'plantvillage' → Add")

if not PLANTDOC_DIR and not PLANTDOC_ZIP:
    print("⚠️  PlantDoc not found — will train with PlantVillage only.")

# ── OUTPUT DIRS ──
PREPARED_DIR = KAGGLE_WORKING / "yolo_dataset"
OUTPUT_DIR = KAGGLE_WORKING / "agri_output"
TRAIN_SPLIT = 0.85
RANDOM_SEED = 42

# ============================================
# CELL 3: Class Definitions (38 PlantVillage classes)
# ============================================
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
    'Soybean leaf':                 24,  # Soybean___healthy (alternate)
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


# ============================================
# CELL 4: Extract PlantVillage Dataset
# ============================================
def extract_plantvillage():
    """Extract/copy PlantVillage dataset and create 85/15 train/val split.

    Supports two modes:
      1. Folder-based: PLANTVILLAGE_DIR points to the auto-extracted folder
         containing images/ and labels/ subdirectories (Kaggle default).
      2. Zip-based: ARCHIVE_ZIP points to archive.zip (fallback).
    """
    print("\n" + "=" * 60)
    print("📦 STEP 1: Extracting PlantVillage Object Detection Dataset")
    print("=" * 60)

    if not PLANTVILLAGE_DIR and (not ARCHIVE_ZIP or not ARCHIVE_ZIP.exists()):
        print("❌ PlantVillage dataset not found! Skipping.")
        return 0

    for split in ['train', 'val']:
        (PREPARED_DIR / 'images' / split).mkdir(parents=True, exist_ok=True)
        (PREPARED_DIR / 'labels' / split).mkdir(parents=True, exist_ok=True)

    # Skip if already extracted
    existing = len(list((PREPARED_DIR / 'images' / 'train').glob('APAS_*')))
    if existing > 50000:
        log(f"⏩ Already extracted ({existing} files). Skipping.")
        return existing

    count = 0
    t0 = time.time()

    # ── MODE A: Folder-based (Kaggle auto-extracted) ──
    if PLANTVILLAGE_DIR:
        log(f"📂 Reading from folder: {PLANTVILLAGE_DIR}")
        images_dir = PLANTVILLAGE_DIR / "images"
        labels_dir = PLANTVILLAGE_DIR / "labels"

        image_files = sorted([
            f for f in images_dir.iterdir()
            if f.suffix.lower() in ('.jpg', '.jpeg', '.png')
        ])
        label_set = {f.stem for f in labels_dir.iterdir() if f.suffix == '.txt'}

        log(f"Found {len(image_files)} images, {len(label_set)} labels")

        # Pair images with labels
        pairs = []
        for img_path in image_files:
            if img_path.stem in label_set:
                lbl_path = labels_dir / f"{img_path.stem}.txt"
                pairs.append((img_path, lbl_path, img_path.name, img_path.stem))

        log(f"Matched {len(pairs)} image-label pairs")

        # Shuffle and split
        random.seed(RANDOM_SEED)
        random.shuffle(pairs)
        split_idx = int(len(pairs) * TRAIN_SPLIT)
        train_pairs = pairs[:split_idx]
        val_pairs = pairs[split_idx:]
        log(f"Split: {len(train_pairs)} train / {len(val_pairs)} val")

        for split_name, split_pairs in [('train', train_pairs), ('val', val_pairs)]:
            for img_src, lbl_src, img_name, stem in split_pairs:
                safe_name = img_name.replace(' ', '_').replace('(', '').replace(')', '')
                safe_stem = stem.replace(' ', '_').replace('(', '').replace(')', '')

                shutil.copy2(img_src, PREPARED_DIR / 'images' / split_name / safe_name)
                shutil.copy2(lbl_src, PREPARED_DIR / 'labels' / split_name / f"{safe_stem}.txt")

                count += 1
                if count % 10000 == 0:
                    elapsed = time.time() - t0
                    log(f"  Copied {count} pairs... ({elapsed:.0f}s)")

    # ── MODE B: Zip-based (fallback) ──
    else:
        log(f"📦 Extracting from zip: {ARCHIVE_ZIP}")
        with zipfile.ZipFile(ARCHIVE_ZIP, 'r') as z:
            all_names = z.namelist()
            images = sorted([n for n in all_names
                             if '/images/' in n and n.lower().endswith(('.jpg', '.jpeg', '.png'))])
            label_set = set(n for n in all_names
                            if '/labels/' in n and n.endswith('.txt'))

            log(f"Found {len(images)} images, {len(label_set)} labels")

            # Pair images with labels
            pairs = []
            for img_path in images:
                img_name = img_path.split('/')[-1]
                stem = os.path.splitext(img_name)[0]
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
                    safe_name = img_name.replace(' ', '_').replace('(', '').replace(')', '')
                    safe_stem = stem.replace(' ', '_').replace('(', '').replace(')', '')

                    img_dest = PREPARED_DIR / 'images' / split_name / safe_name
                    with z.open(img_zip_path) as src, open(img_dest, 'wb') as dst:
                        dst.write(src.read())

                    lbl_dest = PREPARED_DIR / 'labels' / split_name / f"{safe_stem}.txt"
                    with z.open(lbl_zip_path) as src, open(lbl_dest, 'wb') as dst:
                        dst.write(src.read())

                    count += 1
                    if count % 10000 == 0:
                        elapsed = time.time() - t0
                        log(f"  Extracted {count} pairs... ({elapsed:.0f}s)")

    elapsed = time.time() - t0
    log(f"✅ PlantVillage: {count} pairs in {elapsed:.0f}s")
    return count


# ============================================
# CELL 5: Extract PlantDoc Dataset
# ============================================
def extract_plantdoc():
    """Extract/copy PlantDoc, convert CSV annotations to YOLO format.

    Supports two modes:
      1. Folder-based: PLANTDOC_DIR points to the auto-extracted folder
         containing train/ and test/ subdirectories with _annotations.csv
         and image files (Kaggle default).
      2. Zip-based: PLANTDOC_ZIP points to PlantDoc_kaggle.zip (fallback).
    """
    print("\n" + "=" * 60)
    print("📦 STEP 2: Extracting PlantDoc Dataset (CSV → YOLO)")
    print("=" * 60)

    if not PLANTDOC_DIR and (not PLANTDOC_ZIP or not PLANTDOC_ZIP.exists()):
        print("⚠️  PlantDoc dataset not found. Skipping.")
        return 0

    count = 0
    skipped_classes = Counter()

    # ── MODE A: Folder-based (Kaggle auto-extracted) ──
    if PLANTDOC_DIR:
        log(f"📂 Reading from folder: {PLANTDOC_DIR}")

        for csv_split, dest_split in [('train', 'train'), ('test', 'val')]:
            split_dir = PLANTDOC_DIR / csv_split
            csv_file = split_dir / "_annotations.csv"

            if not csv_file.exists():
                log(f"⚠️ {csv_file} not found, skipping {csv_split}")
                continue

            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)

                # Group annotations by filename
                annotations = {}
                for row in reader:
                    fname = row['filename']
                    if fname not in annotations:
                        annotations[fname] = []
                    annotations[fname].append(row)

            log(f"  {csv_split}: {len(annotations)} unique images in CSV")

            for fname, rows in annotations.items():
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

                        x_center = max(0, min(1, ((xmin + xmax) / 2) / w))
                        y_center = max(0, min(1, ((ymin + ymax) / 2) / h))
                        box_w = max(0.001, min(1, (xmax - xmin) / w))
                        box_h = max(0.001, min(1, (ymax - ymin) / h))

                        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
                    else:
                        skipped_classes[cls_name] += 1

                if not yolo_lines:
                    continue

                img_src = split_dir / fname
                if not img_src.exists():
                    continue

                safe_name = f"plantdoc_{fname.replace('%20', '_').replace(' ', '_')}"
                safe_stem = os.path.splitext(safe_name)[0]
                ext = os.path.splitext(safe_name)[1]

                # Truncate long filenames
                if len(safe_name) > 150:
                    name_hash = hashlib.md5(safe_name.encode()).hexdigest()[:12]
                    safe_name = safe_stem[:100] + f"_{name_hash}{ext}"
                    safe_stem = os.path.splitext(safe_name)[0]

                shutil.copy2(img_src, PREPARED_DIR / 'images' / dest_split / safe_name)

                lbl_dest = PREPARED_DIR / 'labels' / dest_split / f"{safe_stem}.txt"
                with open(lbl_dest, 'w') as f:
                    f.write('\n'.join(yolo_lines) + '\n')

                count += 1

    # ── MODE B: Zip-based (fallback) ──
    else:
        log(f"📦 Extracting from zip: {PLANTDOC_ZIP}")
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

                            x_center = max(0, min(1, ((xmin + xmax) / 2) / w))
                            y_center = max(0, min(1, ((ymin + ymax) / 2) / h))
                            box_w = max(0.001, min(1, (xmax - xmin) / w))
                            box_h = max(0.001, min(1, (ymax - ymin) / h))

                            yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
                        else:
                            skipped_classes[cls_name] += 1

                    if not yolo_lines:
                        continue

                    img_zip_path = f"{csv_split}/{fname}"
                    safe_name = f"plantdoc_{fname.replace('%20', '_').replace(' ', '_')}"
                    safe_stem = os.path.splitext(safe_name)[0]
                    ext = os.path.splitext(safe_name)[1]

                    # Truncate long filenames
                    if len(safe_name) > 150:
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


# ============================================
# CELL 6: Create data.yaml
# ============================================
def create_data_yaml():
    """Create YOLO data configuration file."""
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


# ============================================
# CELL 7: Train YOLOv11-Nano on GPU 🚀
# ============================================
def train_model(data_yaml):
    """Train YOLOv11-Nano with field-optimized augmentations."""
    print("\n" + "=" * 60)
    print("🚀 STEP 4: Training YOLOv11-Nano on Kaggle GPU")
    print("=" * 60)

    from ultralytics import YOLO
    import torch

    # GPU check
    if torch.cuda.is_available():
        device = '0'
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1e9
        log(f"🖥️  GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = 'cpu'
        log("⚠️  No GPU detected! Training will be very slow.")

    # Download yolo11n.pt (Ultralytics will auto-download)
    model = YOLO('yolo11n.pt')

    # Batch size: 32 for T4 (16GB), 48 for P100 (16GB), adjust if OOM
    batch_size = 32 if device != 'cpu' else 8

    log(f"Device: {device}, Batch size: {batch_size}")
    print()

    # ╔═══════════════════════════════════════════════╗
    # ║  🔥 TRAINING WITH FIELD-READY AUGMENTATIONS  ║
    # ╚═══════════════════════════════════════════════╝
    results = model.train(
        data=str(data_yaml),
        epochs=100,
        patience=20,               # Early stopping: no improvement for 20 epochs
        batch=batch_size,
        imgsz=640,

        # Field-optimized augmentations
        mosaic=1.0,                # Stitches 4 images — critical for context learning
        mixup=0.1,                 # Blends images — helps with overlapping leaves
        hsv_h=0.015,               # Hue shift (different lighting/sensors)
        hsv_s=0.7,                 # Saturation shift (sun intensity variation)
        hsv_v=0.4,                 # Brightness shift (shadows/clouds)
        degrees=10.0,              # Rotation (imperfect phone angles)
        translate=0.1,             # Translation
        scale=0.5,                 # Scale (distance from leaf)
        fliplr=0.5,               # Horizontal flip

        # Optimization
        optimizer='AdamW',
        lr0=0.001,
        cos_lr=True,               # Cosine annealing LR schedule
        warmup_epochs=3.0,

        # Output
        project=str(OUTPUT_DIR),
        name='agri_field_master',
        save=True,
        save_period=10,            # Checkpoint every 10 epochs
        plots=True,
        verbose=True,
        workers=4,
        device=device,
    )

    print("\n✅ Training complete!")
    return model, results


# ============================================
# CELL 8: Validate & Print Metrics
# ============================================
def validate_model(model, data_yaml):
    """Run validation and print final metrics."""
    print("\n" + "=" * 60)
    print("📊 STEP 5: Validation Results")
    print("=" * 60)

    metrics = model.val(data=str(data_yaml))

    print(f"\n  ┌─────────────────────────────────┐")
    print(f"  │  mAP@50:      {metrics.box.map50:.4f}          │")
    print(f"  │  mAP@50-95:   {metrics.box.map:.4f}          │")
    print(f"  │  Precision:    {metrics.box.mp:.4f}          │")
    print(f"  │  Recall:       {metrics.box.mr:.4f}          │")
    print(f"  └─────────────────────────────────┘")

    if metrics.box.map50 >= 0.70:
        print(f"\n  🎯 PASS — mAP@50 = {metrics.box.map50:.2%} (≥ 70% target)")
    else:
        print(f"\n  ⚠️  Below target — mAP@50 = {metrics.box.map50:.2%}")

    return metrics


# ============================================
# CELL 9: Export for Mobile
# ============================================
def export_model(model):
    """Export to multiple formats for deployment."""
    print("\n" + "=" * 60)
    print("📱 STEP 6: Exporting Models")
    print("=" * 60)

    # Export ONNX (universal, lightweight)
    try:
        onnx_path = model.export(format='onnx', dynamic=True, simplify=True)
        log(f"✅ ONNX exported: {onnx_path}")
    except Exception as e:
        log(f"⚠️  ONNX export failed: {e}")

    # Export TFLite INT8 (for Android)
    try:
        tflite_path = model.export(format='tflite', int8=True)
        log(f"✅ TFLite INT8 exported: {tflite_path}")
    except Exception as e:
        log(f"⚠️  TFLite INT8 export failed: {e}")
        log("   (You can export TFLite locally after downloading best.pt)")

    # Export TorchScript (for PyTorch Mobile)
    try:
        ts_path = model.export(format='torchscript')
        log(f"✅ TorchScript exported: {ts_path}")
    except Exception as e:
        log(f"⚠️  TorchScript export failed: {e}")


# ============================================
# CELL 10: Copy outputs & provide download links
# ============================================
def copy_outputs():
    """Copy best.pt and key files to /kaggle/working/ for easy download."""
    print("\n" + "=" * 60)
    print("📦 STEP 7: Preparing Downloads")
    print("=" * 60)

    # Find best.pt
    best_candidates = list(OUTPUT_DIR.rglob("best.pt"))
    last_candidates = list(OUTPUT_DIR.rglob("last.pt"))

    download_dir = KAGGLE_WORKING / "download"
    download_dir.mkdir(exist_ok=True)

    if best_candidates:
        best_pt = best_candidates[-1]
        shutil.copy2(best_pt, download_dir / "best.pt")
        size_mb = best_pt.stat().st_size / 1e6
        log(f"✅ best.pt ({size_mb:.1f} MB) → {download_dir / 'best.pt'}")
    else:
        log("❌ best.pt not found!")

    if last_candidates:
        last_pt = last_candidates[-1]
        shutil.copy2(last_pt, download_dir / "last.pt")
        log(f"✅ last.pt → {download_dir / 'last.pt'}")

    # Copy training plots
    for pattern in ["results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
                    "labels.jpg", "P_curve.png", "R_curve.png", "F1_curve.png", "PR_curve.png"]:
        matches = list(OUTPUT_DIR.rglob(pattern))
        if matches:
            shutil.copy2(matches[-1], download_dir / pattern)
            log(f"  📊 {pattern}")

    # Copy any exported models
    for ext in ["*.onnx", "*.tflite", "*.torchscript"]:
        matches = list(OUTPUT_DIR.rglob(ext))
        for m in matches:
            shutil.copy2(m, download_dir / m.name)
            log(f"  📦 {m.name}")

    print(f"\n  📥 All downloadable files are in: {download_dir}/")
    print(f"     Go to: Output tab → download/")
    print(f"\n  🏠 After downloading best.pt, place it at:")
    print(f"     Agriculture_tool/models/runs/agri_field_master/weights/best.pt")

    # List everything in download dir
    print(f"\n  📋 Download directory contents:")
    for f in sorted(download_dir.iterdir()):
        size = f.stat().st_size / 1e6
        print(f"     {f.name:40s} {size:8.1f} MB")


# ============================================
# CELL 11: 🚀 RUN FULL PIPELINE
# ============================================
if __name__ == "__main__":
    print("🌱" + "=" * 58 + "🌱")
    print("   AgriVision — Plant Disease Detection · Kaggle GPU Training")
    print("🌱" + "=" * 58 + "🌱")

    total_start = time.time()

    # Step 1 & 2: Extract datasets
    pv_count = extract_plantvillage()
    pd_count = extract_plantdoc()
    total = pv_count + pd_count

    if total == 0:
        print("\n❌ No data extracted!")
        print("   Check that datasets are uploaded and paths are correct.")
        print(f"   PLANTVILLAGE_DIR = {PLANTVILLAGE_DIR}")
        print(f"   ARCHIVE_ZIP      = {ARCHIVE_ZIP}")
        print(f"   PLANTDOC_DIR     = {PLANTDOC_DIR}")
        print(f"   PLANTDOC_ZIP     = {PLANTDOC_ZIP}")
        print(f"\n   Files in /kaggle/input/:")
        if KAGGLE_INPUT.exists():
            for p in sorted(KAGGLE_INPUT.iterdir()):
                print(f"     {p.name}/")
                if p.is_dir():
                    for c in sorted(p.iterdir())[:10]:
                        print(f"       {c.name}")
        raise SystemExit(1)

    print(f"\n📊 Total: {total} images prepared")

    # Step 3: Create data.yaml
    data_yaml = create_data_yaml()

    # Step 4: Train
    model, results = train_model(data_yaml)

    # Step 5: Validate
    validate_model(model, data_yaml)

    # Step 6: Export
    export_model(model)

    # Step 7: Package for download
    copy_outputs()

    total_time = time.time() - total_start
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)

    print("\n" + "=" * 60)
    print(f"🎉 ALL DONE! Total time: {hours}h {minutes}m")
    print("=" * 60)
    print("\n📥 NEXT STEPS:")
    print("   1. Go to 'Output' tab on the right panel")
    print("   2. Download 'download/best.pt'")
    print("   3. Place it at:")
    print("      Agriculture_tool/models/runs/agri_field_master/weights/best.pt")
    print("   4. Run locally: python train.py --export-only")
    print("      (to export TFLite INT8 for Android)")
