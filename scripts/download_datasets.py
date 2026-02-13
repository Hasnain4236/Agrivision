#!/usr/bin/env python3
# filepath: /home/syedhasnainnaqvi/Documents/Agriculture_tool/scripts/download_datasets.py
"""
AgriVision - Dataset Download Script
======================================
Downloads PlantVillage and PlantDoc datasets for training.

Usage:
    python scripts/download_datasets.py --all
    python scripts/download_datasets.py --plantvillage
    python scripts/download_datasets.py --plantdoc
"""
import zipfile
import shutil
import argparse
import subprocess
from pathlib import Path
from loguru import logger

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_file(url: str, dest: Path, description: str = ""):
    """Download a file with progress indication."""
    import urllib.request
    
    logger.info(f"📥 Downloading {description or url}...")
    logger.info(f"   → {dest}")
    
    try:
        urllib.request.urlretrieve(url, str(dest))
        size_mb = dest.stat().st_size / (1024 * 1024)
        logger.success(f"✅ Downloaded {size_mb:.1f} MB")
        return True
    except Exception as e:
        logger.error(f"❌ Download failed: {e}")
        return False


def download_plantvillage():
    """
    Download PlantVillage dataset.
    
    PlantVillage is available on Kaggle: 
    https://www.kaggle.com/datasets/emmarex/plantdisease
    
    Option 1: Use Kaggle CLI (recommended)
    Option 2: Manual download instructions
    """
    dest_dir = ensure_dir(RAW_DIR / "PlantVillage")
    
    if any(dest_dir.iterdir()) if dest_dir.exists() else False:
        logger.info("📂 PlantVillage directory already has files. Skipping download.")
        return True
    
    logger.info("=" * 60)
    logger.info("🌿 PLANTVILLAGE DATASET DOWNLOAD")
    logger.info("=" * 60)
    
    # Try Kaggle CLI first
    try:
        # Check if kaggle is installed
        result = subprocess.run(
            ["kaggle", "--version"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            logger.info("📦 Using Kaggle CLI to download PlantVillage...")
            subprocess.run(
                [
                    "kaggle", "datasets", "download",
                    "-d", "emmarex/plantdisease",
                    "-p", str(RAW_DIR),
                    "--unzip"
                ],
                check=True
            )
            
            # Reorganize if needed
            extracted = RAW_DIR / "PlantVillage"
            if not extracted.exists():
                # Check common extraction patterns
                for candidate in ["plantvillage dataset", "New Plant Diseases Dataset"]:
                    alt = RAW_DIR / candidate
                    if alt.exists():
                        shutil.move(str(alt), str(extracted))
                        break
            
            logger.success("✅ PlantVillage dataset downloaded via Kaggle!")
            return True
    except FileNotFoundError:
        logger.info("ℹ️  Kaggle CLI not found.")
    except subprocess.CalledProcessError as e:
        logger.warning(f"⚠️ Kaggle download failed: {e}")
    
    # Fallback: Instructions for manual download
    logger.info("")
    logger.info("📋 MANUAL DOWNLOAD INSTRUCTIONS:")
    logger.info("   1. Visit: https://www.kaggle.com/datasets/emmarex/plantdisease")
    logger.info("   2. Click 'Download' (requires free Kaggle account)")
    logger.info(f"   3. Extract to: {dest_dir}")
    logger.info("")
    logger.info("   Expected structure after extraction:")
    logger.info("   data/raw/PlantVillage/")
    logger.info("   ├── Corn_(maize)___Common_rust_/")
    logger.info("   ├── Corn_(maize)___Northern_Leaf_Blight/")
    logger.info("   ├── Corn_(maize)___healthy/")
    logger.info("   ├── Potato___Early_blight/")
    logger.info("   ├── Potato___Late_blight/")
    logger.info("   ├── Potato___healthy/")
    logger.info("   ├── Tomato___Bacterial_spot/")
    logger.info("   ├── Tomato___Early_blight/")
    logger.info("   └── Tomato___healthy/")
    logger.info("")
    logger.info("   Alternative: Install Kaggle CLI with:")
    logger.info("   pip install kaggle")
    logger.info("   Then place your kaggle.json in ~/.kaggle/")
    
    return False


def download_plantdoc():
    """
    Download PlantDoc dataset from GitHub.
    
    PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset
    """
    dest_dir = ensure_dir(RAW_DIR / "PlantDoc")
    
    if any(dest_dir.iterdir()) if dest_dir.exists() else False:
        logger.info("📂 PlantDoc directory already has files. Skipping download.")
        return True
    
    logger.info("=" * 60)
    logger.info("🌿 PLANTDOC DATASET DOWNLOAD")
    logger.info("=" * 60)
    
    # Try git clone
    try:
        result = subprocess.run(
            ["git", "--version"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            logger.info("📦 Cloning PlantDoc from GitHub...")
            clone_dir = RAW_DIR / "PlantDoc-repo"
            
            subprocess.run(
                [
                    "git", "clone", "--depth", "1",
                    "https://github.com/pratikkayal/PlantDoc-Dataset.git",
                    str(clone_dir)
                ],
                check=True
            )
            
            # Move relevant files
            if clone_dir.exists():
                for item in clone_dir.iterdir():
                    if item.name != ".git":
                        target = dest_dir / item.name
                        if item.is_dir():
                            shutil.copytree(str(item), str(target), dirs_exist_ok=True)
                        else:
                            shutil.copy2(str(item), str(target))
                
                # Cleanup repo
                shutil.rmtree(str(clone_dir), ignore_errors=True)
            
            logger.success("✅ PlantDoc dataset downloaded from GitHub!")
            return True
    except FileNotFoundError:
        logger.info("ℹ️  Git not found.")
    except subprocess.CalledProcessError as e:
        logger.warning(f"⚠️ Git clone failed: {e}")
    
    # Fallback: Direct ZIP download
    zip_url = "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip"
    zip_path = RAW_DIR / "plantdoc.zip"
    
    logger.info("📦 Trying direct ZIP download...")
    
    if download_file(zip_url, zip_path, "PlantDoc Dataset"):
        try:
            with zipfile.ZipFile(str(zip_path), 'r') as zf:
                zf.extractall(str(RAW_DIR))
            
            # Rename extracted folder
            extracted = RAW_DIR / "PlantDoc-Dataset-master"
            if extracted.exists():
                shutil.move(str(extracted), str(dest_dir))
            
            zip_path.unlink()
            logger.success("✅ PlantDoc dataset extracted!")
            return True
        except Exception as e:
            logger.error(f"❌ Extraction failed: {e}")
    
    # Final fallback: Manual instructions
    logger.info("")
    logger.info("📋 MANUAL DOWNLOAD INSTRUCTIONS:")
    logger.info("   1. Visit: https://github.com/pratikkayal/PlantDoc-Dataset")
    logger.info("   2. Click 'Code' → 'Download ZIP'")
    logger.info(f"   3. Extract to: {dest_dir}")
    
    return False


def verify_datasets():
    """Verify that datasets are properly downloaded and structured."""
    logger.info("")
    logger.info("=" * 60)
    logger.info("🔍 VERIFYING DATASETS")
    logger.info("=" * 60)
    
    # Check PlantVillage
    pv_dir = RAW_DIR / "PlantVillage"
    if pv_dir.exists():
        folders = [d for d in pv_dir.iterdir() if d.is_dir()]
        total_images = sum(
            1 for d in folders for f in d.rglob("*")
            if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}
        )
        logger.info(f"🌿 PlantVillage: {len(folders)} classes, {total_images} images")
    else:
        logger.warning("⚠️ PlantVillage: NOT FOUND")
    
    # Check PlantDoc
    pd_dir = RAW_DIR / "PlantDoc"
    if pd_dir.exists():
        total_files = sum(1 for f in pd_dir.rglob("*") if f.is_file())
        logger.info(f"🌿 PlantDoc: {total_files} files")
    else:
        logger.warning("⚠️ PlantDoc: NOT FOUND")
    
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download AgriVision training datasets")
    parser.add_argument("--all", action="store_true", help="Download all datasets")
    parser.add_argument("--plantvillage", action="store_true", help="Download PlantVillage only")
    parser.add_argument("--plantdoc", action="store_true", help="Download PlantDoc only")
    parser.add_argument("--verify", action="store_true", help="Verify existing datasets")
    args = parser.parse_args()
    
    if not any([args.all, args.plantvillage, args.plantdoc, args.verify]):
        args.all = True
    
    ensure_dir(RAW_DIR)
    
    if args.all or args.plantvillage:
        download_plantvillage()
    
    if args.all or args.plantdoc:
        download_plantdoc()
    
    verify_datasets()
