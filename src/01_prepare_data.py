"""
AgriVision - Data Preparation Pipeline
========================================
Prepares PlantDoc + PlantVillage datasets for YOLOv11 training.
Handles:
  - Directory structure creation
  - Label standardization
  - YOLO format conversion
  - Train/Val split
  - data.yaml generation
"""
import shutil
import random
import yaml
from pathlib import Path
from loguru import logger

import sys
sys.path.append(str(Path(__file__).parent))
from utils.config import (
    RAW_DIR, PROCESSED_DIR, DISEASE_CLASSES
)
from utils.helpers import ensure_dir, get_image_files, timer


# ============================================
# CONFIGURATION
# ============================================
TRAIN_SPLIT = 0.85  # 85% train, 15% validation
RANDOM_SEED = 42


def create_directory_structure():
    """Creates the standard YOLO directory structure."""
    logger.info("📁 Creating YOLO directory structure...")
    
    for split in ['train', 'val', 'test']:
        for dtype in ['images', 'labels']:
            path = ensure_dir(PROCESSED_DIR / dtype / split)
            logger.info(f"  Created: {path}")
    
    logger.success("✅ Directory structure ready.")


def create_yaml_config():
    """Generates the data.yaml file required by YOLO training."""
    config = {
        'path': str(PROCESSED_DIR.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': len(DISEASE_CLASSES),
        'names': {i: name for i, name in enumerate(DISEASE_CLASSES)}
    }
    
    yaml_path = PROCESSED_DIR / "data.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    logger.success(f"✅ data.yaml created at {yaml_path}")
    return yaml_path


def convert_bbox_to_yolo(img_width, img_height, x_min, y_min, x_max, y_max):
    """Convert bounding box from [x_min, y_min, x_max, y_max] to YOLO format.
    
    YOLO format: [x_center, y_center, width, height] (all normalized 0-1)
    """
    x_center = ((x_min + x_max) / 2) / img_width
    y_center = ((y_min + y_max) / 2) / img_height
    width = (x_max - x_min) / img_width
    height = (y_max - y_min) / img_height
    
    # Clamp values to [0, 1]
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    width = max(0, min(1, width))
    height = max(0, min(1, height))
    
    return x_center, y_center, width, height


def convert_classification_to_detection(image_path, class_id):
    """Convert a classification-style image (full image = one class) to YOLO detection format.
    
    For PlantVillage images where the entire image is the subject,
    we create a bounding box covering 80-95% of the image (with slight randomization).
    """
    from PIL import Image
    
    img = Image.open(image_path)
    w, h = img.size
    
    # Random margin to add variety (5-10% margin on each side)
    margin = random.uniform(0.05, 0.10)
    
    x_center = 0.5
    y_center = 0.5
    box_width = 1.0 - (2 * margin)
    box_height = 1.0 - (2 * margin)
    
    return f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"


@timer
def process_plantvillage(raw_plantvillage_dir: Path):
    """Process PlantVillage dataset.
    
    Expected structure:
    raw/PlantVillage/
        ├── Corn_(maize)___Common_rust_/
        ├── Corn_(maize)___Northern_Leaf_Blight/
        ├── Corn_(maize)___healthy/
        ├── Potato___Early_blight/
        └── ...
    """
    if not raw_plantvillage_dir.exists():
        logger.warning(f"⚠️ PlantVillage directory not found: {raw_plantvillage_dir}")
        logger.info("📥 Please download PlantVillage dataset and place it in data/raw/PlantVillage/")
        return 0
    
    # Mapping from PlantVillage folder names to our class names
    # With the 38-class model, our class names match PlantVillage naming directly
    PLANTVILLAGE_MAP = {
        'Apple___Apple_scab': 'Apple___Apple_scab',
        'Apple___Black_rot': 'Apple___Black_rot',
        'Apple___Cedar_apple_rust': 'Apple___Cedar_apple_rust',
        'Apple___healthy': 'Apple___healthy',
        'Blueberry___healthy': 'Blueberry___healthy',
        'Cherry_(including_sour)___Powdery_mildew': 'Cherry___Powdery_mildew',
        'Cherry_(including_sour)___healthy': 'Cherry___healthy',
        'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 'Corn___Cercospora_leaf_spot Gray_leaf_spot',
        'Corn_(maize)___Common_rust_': 'Corn___Common_rust',
        'Corn_(maize)___Northern_Leaf_Blight': 'Corn___Northern_Leaf_Blight',
        'Corn_(maize)___healthy': 'Corn___healthy',
        'Grape___Black_rot': 'Grape___Black_rot',
        'Grape___Esca_(Black_Measles)': 'Grape___Esca_(Black_Measles)',
        'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
        'Grape___healthy': 'Grape___healthy',
        'Orange___Haunglongbing_(Citrus_greening)': 'Orange___Haunglongbing_(Citrus_greening)',
        'Peach___Bacterial_spot': 'Peach___Bacterial_spot',
        'Peach___healthy': 'Peach___healthy',
        'Pepper,_bell___Bacterial_spot': 'Pepper,_bell___Bacterial_spot',
        'Pepper,_bell___healthy': 'Pepper,_bell___healthy',
        'Potato___Early_blight': 'Potato___Early_blight',
        'Potato___Late_blight': 'Potato___Late_blight',
        'Potato___healthy': 'Potato___healthy',
        'Raspberry___healthy': 'Raspberry___healthy',
        'Soybean___healthy': 'Soybean___healthy',
        'Squash___Powdery_mildew': 'Squash___Powdery_mildew',
        'Strawberry___Leaf_scorch': 'Strawberry___Leaf_scorch',
        'Strawberry___healthy': 'Strawberry___healthy',
        'Tomato___Bacterial_spot': 'Tomato___Bacterial_spot',
        'Tomato___Early_blight': 'Tomato___Early_blight',
        'Tomato___Late_blight': 'Tomato___Late_blight',
        'Tomato___Leaf_Mold': 'Tomato___Leaf_Mold',
        'Tomato___Septoria_leaf_spot': 'Tomato___Septoria_leaf_spot',
        'Tomato___Spider_mites Two-spotted_spider_mite': 'Tomato___Spider_mites Two-spotted_spider_mite',
        'Tomato___Target_Spot': 'Tomato___Target_Spot',
        'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
        'Tomato___Tomato_mosaic_virus': 'Tomato___Tomato_mosaic_virus',
        'Tomato___healthy': 'Tomato___healthy',
    }
    
    processed_count = 0
    
    for pv_folder, our_class in PLANTVILLAGE_MAP.items():
        folder_path = raw_plantvillage_dir / pv_folder
        if not folder_path.exists():
            logger.warning(f"  Skipping missing folder: {pv_folder}")
            continue
        
        class_id = DISEASE_CLASSES.index(our_class)
        images = get_image_files(folder_path)
        
        # Shuffle and split
        random.seed(RANDOM_SEED)
        random.shuffle(images)
        split_idx = int(len(images) * TRAIN_SPLIT)
        
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        for split_name, split_images in [('train', train_images), ('val', val_images)]:
            for img_path in split_images:
                # Copy image
                dest_img = PROCESSED_DIR / 'images' / split_name / f"{our_class}_{img_path.stem}{img_path.suffix}"
                shutil.copy2(img_path, dest_img)
                
                # Create YOLO label
                label_line = convert_classification_to_detection(img_path, class_id)
                dest_label = PROCESSED_DIR / 'labels' / split_name / f"{our_class}_{img_path.stem}.txt"
                with open(dest_label, 'w') as f:
                    f.write(label_line + '\n')
                
                processed_count += 1
        
        logger.info(f"  ✅ {our_class}: {len(train_images)} train, {len(val_images)} val")
    
    return processed_count


@timer
def process_plantdoc(raw_plantdoc_dir: Path):
    """Process PlantDoc dataset (already has bounding box annotations).
    
    Expected structure:
    raw/PlantDoc/
        ├── train/
        │   ├── images/
        │   └── labels/  (or annotations in XML/JSON)
        └── test/
    """
    if not raw_plantdoc_dir.exists():
        logger.warning(f"⚠️ PlantDoc directory not found: {raw_plantdoc_dir}")
        logger.info("📥 Please download PlantDoc dataset and place it in data/raw/PlantDoc/")
        return 0
    
    logger.info("📋 Processing PlantDoc dataset...")
    processed_count = 0
    
    # PlantDoc typically comes with annotations
    # Process based on available format
    for split in ['train', 'test']:
        img_dir = raw_plantdoc_dir / split / 'images'
        label_dir = raw_plantdoc_dir / split / 'labels'
        
        if not img_dir.exists():
            continue
        
        dest_split = 'train' if split == 'train' else 'val'
        images = get_image_files(img_dir)
        
        for img_path in images:
            # Copy image
            dest_img = PROCESSED_DIR / 'images' / dest_split / f"plantdoc_{img_path.name}"
            shutil.copy2(img_path, dest_img)
            
            # Copy corresponding label if exists
            label_path = label_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                dest_label = PROCESSED_DIR / 'labels' / dest_split / f"plantdoc_{img_path.stem}.txt"
                shutil.copy2(label_path, dest_label)
            
            processed_count += 1
    
    logger.info(f"  ✅ PlantDoc: {processed_count} images processed")
    return processed_count


def print_dataset_summary():
    """Print a summary of the processed dataset."""
    print("\n" + "=" * 60)
    print("📊 DATASET SUMMARY")
    print("=" * 60)
    
    for split in ['train', 'val', 'test']:
        img_dir = PROCESSED_DIR / 'images' / split
        label_dir = PROCESSED_DIR / 'labels' / split
        
        num_images = len(get_image_files(img_dir)) if img_dir.exists() else 0
        num_labels = len(list(label_dir.glob('*.txt'))) if label_dir.exists() else 0
        
        print(f"  {split.upper():>5}: {num_images} images, {num_labels} labels")
    
    print(f"\n  Classes: {len(DISEASE_CLASSES)}")
    for i, cls in enumerate(DISEASE_CLASSES):
        print(f"    [{i:2d}] {cls}")
    
    print("=" * 60)


# ============================================
# MAIN EXECUTION
# ============================================
if __name__ == "__main__":
    print("🚀 AgriVision Data Preparation Pipeline")
    print("=" * 50)
    
    # Step 1: Create directory structure
    create_directory_structure()
    
    # Step 2: Create YOLO config
    create_yaml_config()
    
    # Step 3: Process datasets
    pv_count = process_plantvillage(RAW_DIR / "PlantVillage")
    pd_count = process_plantdoc(RAW_DIR / "PlantDoc")
    
    total = pv_count + pd_count
    
    # Step 4: Summary
    print_dataset_summary()
    
    if total == 0:
        print("\n⚠️  No datasets found! Please download:")
        print("   1. PlantVillage → data/raw/PlantVillage/")
        print("      https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
        print("   2. PlantDoc → data/raw/PlantDoc/")
        print("      https://github.com/pratikkayal/PlantDoc-Dataset")
        print("\n   Then re-run this script.")
    else:
        print(f"\n✅ Successfully processed {total} images!")
        print("   Ready for training with: python src/02_train_model.py")
