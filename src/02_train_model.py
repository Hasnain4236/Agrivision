"""
AgriVision - YOLOv11 Training Engine
======================================
Trains YOLOv11-Nano for plant disease detection.
Features:
  - Farm-optimized augmentation pipeline
  - Automatic best model selection
  - TFLite export for mobile deployment
  - Comprehensive training metrics logging
"""
import sys
from pathlib import Path

from loguru import logger

sys.path.append(str(Path(__file__).parent))
from utils.config import (
    DISEASE_CLASSES,
    IMAGE_SIZE,
    MODELS_DIR,
    PROCESSED_DIR,
    TRAINING_CONFIG,
    YOLO_BASE_MODEL,
)
from utils.helpers import ensure_dir, timer


@timer
def train_agri_model(
    resume: bool = False,
    epochs: int | None = None,
    batch_size: int | None = None,
    model_name: str = "agri_vision_v1"
):
    """
    Train YOLOv11-Nano on the agricultural dataset.
    
    Args:
        resume: Whether to resume from last checkpoint
        epochs: Override default epochs
        batch_size: Override default batch size
        model_name: Name for this training run
    """
    from ultralytics import YOLO
    
    data_yaml = PROCESSED_DIR / "data.yaml"
    if not data_yaml.exists():
        logger.error("❌ data.yaml not found! Run 01_prepare_data.py first.")
        sys.exit(1)
    
    # Load model
    if resume and (MODELS_DIR / f"{model_name}_last.pt").exists():
        logger.info("🔄 Resuming from last checkpoint...")
        model = YOLO(str(MODELS_DIR / f"{model_name}_last.pt"))
    else:
        logger.info(f"📦 Loading base model: {YOLO_BASE_MODEL}")
        model = YOLO(YOLO_BASE_MODEL)
    
    # Training configuration
    train_epochs = epochs or TRAINING_CONFIG['epochs']
    train_batch = batch_size or TRAINING_CONFIG['batch_size']
    
    logger.info(f"🚀 Starting training: {train_epochs} epochs, batch={train_batch}")
    logger.info(f"📊 Dataset: {data_yaml}")
    logger.info(f"🏷️  Classes: {len(DISEASE_CLASSES)}")
    
    # Train with farm-optimized hyperparameters
    results = model.train(
        data=str(data_yaml),
        epochs=train_epochs,
        imgsz=IMAGE_SIZE,
        batch=train_batch,
        name=model_name,
        project=str(MODELS_DIR / "runs"),
        
        # Farm-Optimized Augmentation
        mosaic=TRAINING_CONFIG['mosaic'],
        hsv_h=TRAINING_CONFIG['hsv_h'],        # Handle different lighting
        hsv_s=TRAINING_CONFIG['hsv_s'],         # Handle sun/shade
        hsv_v=TRAINING_CONFIG['hsv_v'],         # Handle brightness variation
        fliplr=TRAINING_CONFIG['fliplr'],       # Left-right flip
        translate=TRAINING_CONFIG['translate'],  # Slight position shift
        scale=TRAINING_CONFIG['scale'],          # Handle different zoom levels
        
        # Training Stability
        patience=15,              # Early stopping patience
        save=True,                # Save checkpoints
        save_period=10,           # Save every 10 epochs
        plots=True,               # Generate training plots
        verbose=True,
        
        # Performance
        workers=4,
        device='0' if _has_gpu() else 'cpu',
    )
    
    logger.success("✅ Training complete!")
    return model, results


def _has_gpu():
    """Check if CUDA GPU is available."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@timer
def validate_model(model, data_yaml: str | None = None):
    """Run validation and print detailed metrics."""
    if data_yaml is None:
        data_yaml = str(PROCESSED_DIR / "data.yaml")
    
    logger.info("📊 Running validation...")
    
    metrics = model.val(data=data_yaml)
    
    # Print results
    print("\n" + "=" * 60)
    print("📊 VALIDATION RESULTS")
    print("=" * 60)
    print(f"  mAP@50:      {metrics.box.map50:.4f}")
    print(f"  mAP@50-95:   {metrics.box.map:.4f}")
    print(f"  Precision:    {metrics.box.mp:.4f}")
    print(f"  Recall:       {metrics.box.mr:.4f}")
    print("=" * 60)
    
    # Check if meets target
    if metrics.box.map50 >= 0.70:
        logger.success(f"🎯 Model PASSES target (mAP@50 = {metrics.box.map50:.2%} >= 70%)")
    else:
        logger.warning(f"⚠️ Model below target (mAP@50 = {metrics.box.map50:.2%} < 70%)")
        logger.info("   Consider: more data, more epochs, or hyperparameter tuning")
    
    return metrics


@timer
def export_for_mobile(model, format: str = 'tflite'):
    """Export model for mobile deployment.
    
    Args:
        model: Trained YOLO model
        format: Export format ('tflite', 'onnx', 'coreml')
    """
    logger.info(f"📱 Exporting model to {format.upper()}...")
    
    ensure_dir(MODELS_DIR)
    
    if format == 'tflite':
        path = model.export(format='tflite', int8=True, imgsz=IMAGE_SIZE)
        logger.success(f"✅ TFLite model exported: {path}")
        logger.info("   Int8 quantized — optimized for mobile NPU")
    elif format == 'onnx':
        path = model.export(format='onnx', dynamic=True, simplify=True)
        logger.success(f"✅ ONNX model exported: {path}")
    elif format == 'coreml':
        path = model.export(format='coreml', nms=True)
        logger.success(f"✅ CoreML model exported: {path}")
    else:
        logger.error(f"❌ Unknown format: {format}")
        return None
    
    return path


def run_inference_demo(model, image_path: str):
    """Run inference on a single image for demonstration."""
    logger.info(f"🔍 Running inference on: {image_path}")
    
    results = model(image_path, conf=0.25)
    
    for result in results:
        boxes = result.boxes
        if len(boxes) == 0:
            print("  No detections found.")
            continue
        
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = DISEASE_CLASSES[cls_id] if cls_id < len(DISEASE_CLASSES) else f"class_{cls_id}"
            xyxy = box.xyxy[0].tolist()
            
            print(f"  🔬 {cls_name} | Confidence: {conf:.1%} | Box: {xyxy}")
    
    return results


# ============================================
# MAIN EXECUTION
# ============================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="AgriVision Training Engine")
    parser.add_argument('--epochs', type=int, default=None, help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=None, help='Batch size')
    parser.add_argument('--resume', action='store_true', help='Resume training')
    parser.add_argument('--export-only', action='store_true', help='Only export existing model')
    parser.add_argument('--demo', type=str, default=None, help='Run inference on image')
    args = parser.parse_args()
    
    print("🌱 AgriVision Training Engine")
    print("=" * 50)
    
    if args.export_only:
        from ultralytics import YOLO
        best_model_path = MODELS_DIR / "runs" / "agri_vision_v1" / "weights" / "best.pt"
        if best_model_path.exists():
            model = YOLO(str(best_model_path))
            export_for_mobile(model, 'tflite')
        else:
            logger.error("❌ No trained model found. Train first!")
    elif args.demo:
        from ultralytics import YOLO
        best_model_path = MODELS_DIR / "runs" / "agri_vision_v1" / "weights" / "best.pt"
        model = YOLO(str(best_model_path))
        run_inference_demo(model, args.demo)
    else:
        # Full training pipeline
        model, results = train_agri_model(
            resume=args.resume,
            epochs=args.epochs,
            batch_size=args.batch
        )
        validate_model(model)
        export_for_mobile(model, 'tflite')
        
        print("\n✅ Full pipeline complete!")
        print("   Best model: models/runs/agri_vision_v1/weights/best.pt")
        print("   Mobile model: exported as TFLite (Int8)")
