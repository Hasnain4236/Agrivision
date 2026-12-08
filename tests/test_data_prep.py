"""
AgriVision - Unit Tests for Data Preparation
==============================================
Tests directory creation, YOLO config generation, and bbox conversion.
"""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from importlib import import_module

prep_module = import_module('01_prepare_data')


class TestBBoxConversion:
    """Tests for bounding box format conversion."""
    
    def test_basic_conversion(self):
        x_c, y_c, w, h = prep_module.convert_bbox_to_yolo(
            img_width=640, img_height=480,
            x_min=100, y_min=100, x_max=300, y_max=300
        )
        
        assert abs(x_c - 0.3125) < 0.001  # (100+300)/2 / 640
        assert abs(y_c - 0.4167) < 0.001  # (100+300)/2 / 480
        assert abs(w - 0.3125) < 0.001    # 200/640
        assert abs(h - 0.4167) < 0.001    # 200/480
    
    def test_full_image_bbox(self):
        x_c, y_c, w, h = prep_module.convert_bbox_to_yolo(
            img_width=640, img_height=640,
            x_min=0, y_min=0, x_max=640, y_max=640
        )
        
        assert abs(x_c - 0.5) < 0.001
        assert abs(y_c - 0.5) < 0.001
        assert abs(w - 1.0) < 0.001
        assert abs(h - 1.0) < 0.001
    
    def test_values_clamped_to_0_1(self):
        x_c, y_c, w, h = prep_module.convert_bbox_to_yolo(
            img_width=100, img_height=100,
            x_min=-10, y_min=-10, x_max=200, y_max=200
        )
        
        assert 0 <= x_c <= 1
        assert 0 <= y_c <= 1
        assert 0 <= w <= 1
        assert 0 <= h <= 1
    
    def test_zero_size_bbox(self):
        x_c, y_c, w, h = prep_module.convert_bbox_to_yolo(
            img_width=640, img_height=480,
            x_min=100, y_min=100, x_max=100, y_max=100
        )
        
        assert w == 0
        assert h == 0

    def test_small_bbox(self):
        x_c, y_c, w, h = prep_module.convert_bbox_to_yolo(
            img_width=640, img_height=480,
            x_min=0, y_min=0, x_max=1, y_max=1
        )
        assert x_c > 0
        assert y_c > 0
        assert w > 0
        assert h > 0

    def test_corner_bbox(self):
        """Bounding box in the corner of the image."""
        x_c, y_c, w, h = prep_module.convert_bbox_to_yolo(
            img_width=640, img_height=480,
            x_min=0, y_min=0, x_max=100, y_max=100
        )
        # Center should be near top-left
        assert x_c < 0.2
        assert y_c < 0.3

    def test_non_square_image(self):
        x_c, y_c, w, h = prep_module.convert_bbox_to_yolo(
            img_width=1920, img_height=1080,
            x_min=960, y_min=540, x_max=1920, y_max=1080
        )
        assert abs(x_c - 0.75) < 0.001
        assert abs(y_c - 0.75) < 0.001


class TestDirectoryStructure:
    """Tests for YOLO directory creation."""
    
    def test_structure_creation(self, tmp_path, monkeypatch):
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', tmp_path)
        prep_module.create_directory_structure()
        
        for split in ['train', 'val', 'test']:
            assert (tmp_path / 'images' / split).exists()
            assert (tmp_path / 'labels' / split).exists()

    def test_structure_idempotent(self, tmp_path, monkeypatch):
        """Creating structure twice should not fail."""
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', tmp_path)
        prep_module.create_directory_structure()
        prep_module.create_directory_structure()  # Second call
        
        for split in ['train', 'val', 'test']:
            assert (tmp_path / 'images' / split).exists()


class TestYamlConfig:
    """Tests for data.yaml generation."""
    
    def test_yaml_creation(self, tmp_path, monkeypatch):
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', tmp_path)
        yaml_path = prep_module.create_yaml_config()
        
        assert yaml_path.exists()
        
        with open(yaml_path) as f:
            config = yaml.safe_load(f)
        
        assert 'path' in config
        assert 'train' in config
        assert 'val' in config
        assert 'nc' in config
        assert 'names' in config
        assert config['nc'] == len(config['names'])

    def test_yaml_has_correct_paths(self, tmp_path, monkeypatch):
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', tmp_path)
        yaml_path = prep_module.create_yaml_config()
        
        with open(yaml_path) as f:
            config = yaml.safe_load(f)
        
        assert config['train'] == 'images/train'
        assert config['val'] == 'images/val'
        assert config['test'] == 'images/test'

    def test_yaml_class_count_matches_disease_classes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', tmp_path)
        yaml_path = prep_module.create_yaml_config()
        
        with open(yaml_path) as f:
            config = yaml.safe_load(f)
        
        from utils.config import DISEASE_CLASSES
        assert config['nc'] == len(DISEASE_CLASSES)

    def test_yaml_names_are_indexed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', tmp_path)
        yaml_path = prep_module.create_yaml_config()
        
        with open(yaml_path) as f:
            config = yaml.safe_load(f)
        
        # Check names are indexed from 0
        names = config['names']
        assert 0 in names


class TestConvertClassificationToDetection:
    """Tests for converting classification images to YOLO detection format."""

    def test_output_format(self, tmp_path):
        """Test that output is a valid YOLO label line."""
        from PIL import Image
        img_path = tmp_path / "test.jpg"
        img = Image.new('RGB', (200, 200), color='green')
        img.save(img_path)
        
        label_line = prep_module.convert_classification_to_detection(img_path, 5)
        parts = label_line.strip().split()
        assert len(parts) == 5
        assert parts[0] == '5'  # class id
        # All values should be valid floats
        for part in parts[1:]:
            val = float(part)
            assert 0 <= val <= 1

    def test_center_is_approximately_05(self, tmp_path):
        """Center should always be 0.5."""
        from PIL import Image
        img_path = tmp_path / "test.jpg"
        img = Image.new('RGB', (300, 300), color='red')
        img.save(img_path)
        
        label_line = prep_module.convert_classification_to_detection(img_path, 0)
        parts = label_line.strip().split()
        x_c = float(parts[1])
        y_c = float(parts[2])
        assert abs(x_c - 0.5) < 0.001
        assert abs(y_c - 0.5) < 0.001

    def test_box_covers_most_of_image(self, tmp_path):
        """Box should cover 80-95% of the image."""
        from PIL import Image
        img_path = tmp_path / "test.jpg"
        img = Image.new('RGB', (100, 100), color='blue')
        img.save(img_path)
        
        label_line = prep_module.convert_classification_to_detection(img_path, 3)
        parts = label_line.strip().split()
        w = float(parts[3])
        h = float(parts[4])
        assert 0.7 < w < 1.0
        assert 0.7 < h < 1.0


class TestProcessPlantVillage:
    """Tests for PlantVillage processing."""

    def test_missing_directory_returns_zero(self, tmp_path, monkeypatch):
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', tmp_path)
        count = prep_module.process_plantvillage(tmp_path / "nonexistent")
        assert count == 0

    def test_process_with_fake_dataset(self, tmp_path, monkeypatch):
        """Test processing with a synthetic PlantVillage structure."""
        from PIL import Image

        # Set up PROCESSED_DIR to tmp_path output area
        out_dir = tmp_path / "processed"
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', out_dir)

        # Create output directory structure
        for split in ['train', 'val', 'test']:
            (out_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (out_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

        # Create a fake PlantVillage directory with one known class
        pv_dir = tmp_path / "PlantVillage"
        corn_dir = pv_dir / "Corn_(maize)___Common_rust_"
        corn_dir.mkdir(parents=True)

        # Create 4 tiny images (so we get both train and val after split)
        for i in range(4):
            img = Image.new('RGB', (100, 100), color='red')
            img.save(corn_dir / f"img_{i}.jpg")

        count = prep_module.process_plantvillage(pv_dir)
        assert count == 4

        # Should have images in train and val
        train_imgs = list((out_dir / 'images' / 'train').iterdir())
        val_imgs = list((out_dir / 'images' / 'val').iterdir())
        assert len(train_imgs) + len(val_imgs) == 4
        assert len(train_imgs) > 0
        assert len(val_imgs) > 0

        # Should have labels for each image
        train_labels = list((out_dir / 'labels' / 'train').iterdir())
        val_labels = list((out_dir / 'labels' / 'val').iterdir())
        assert len(train_labels) + len(val_labels) == 4

        # Check label content is valid YOLO format
        any_label = train_labels[0] if train_labels else val_labels[0]
        content = any_label.read_text().strip()
        parts = content.split()
        assert len(parts) == 5
        assert int(parts[0]) >= 0  # class_id
        for p in parts[1:]:
            assert 0 <= float(p) <= 1

    def test_skips_missing_class_folders(self, tmp_path, monkeypatch):
        """Folders that don't exist in the raw dir should be skipped."""
        from PIL import Image

        out_dir = tmp_path / "processed"
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', out_dir)

        for split in ['train', 'val', 'test']:
            (out_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (out_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

        # Create PlantVillage dir with only one class folder (others missing)
        pv_dir = tmp_path / "PlantVillage"
        pv_dir.mkdir()
        healthy_dir = pv_dir / "Corn_(maize)___healthy"
        healthy_dir.mkdir()

        img = Image.new('RGB', (50, 50), color='green')
        img.save(healthy_dir / "test.jpg")

        count = prep_module.process_plantvillage(pv_dir)
        # Only 1 image from the one class that exists
        assert count == 1


class TestProcessPlantDoc:
    """Tests for PlantDoc processing."""

    def test_missing_directory_returns_zero(self, tmp_path, monkeypatch):
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', tmp_path)
        count = prep_module.process_plantdoc(tmp_path / "nonexistent")
        assert count == 0

    def test_process_with_fake_dataset(self, tmp_path, monkeypatch):
        """Test processing with a synthetic PlantDoc structure."""
        from PIL import Image

        out_dir = tmp_path / "processed"
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', out_dir)

        for split in ['train', 'val', 'test']:
            (out_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (out_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

        # Create PlantDoc structure: train/images, train/labels, test/images, test/labels
        pd_dir = tmp_path / "PlantDoc"
        for split in ['train', 'test']:
            (pd_dir / split / 'images').mkdir(parents=True)
            (pd_dir / split / 'labels').mkdir(parents=True)

        # Create images + labels in train
        for i in range(3):
            img = Image.new('RGB', (80, 80), color='blue')
            img.save(pd_dir / 'train' / 'images' / f"leaf_{i}.jpg")
            (pd_dir / 'train' / 'labels' / f"leaf_{i}.txt").write_text("0 0.5 0.5 0.8 0.8\n")

        # Create images in test (some with labels, some without)
        for i in range(2):
            img = Image.new('RGB', (80, 80), color='yellow')
            img.save(pd_dir / 'test' / 'images' / f"test_{i}.jpg")

        # Only one test image has a label
        (pd_dir / 'test' / 'labels' / "test_0.txt").write_text("1 0.5 0.5 0.6 0.6\n")

        count = prep_module.process_plantdoc(pd_dir)
        assert count == 5  # 3 train + 2 test

        # Train images go to train split
        train_imgs = list((out_dir / 'images' / 'train').iterdir())
        assert len(train_imgs) == 3
        # Test images go to val split
        val_imgs = list((out_dir / 'images' / 'val').iterdir())
        assert len(val_imgs) == 2

        # Labels: 3 train labels + 1 test label (test_1 has no label)
        train_labels = list((out_dir / 'labels' / 'train').iterdir())
        val_labels = list((out_dir / 'labels' / 'val').iterdir())
        assert len(train_labels) == 3
        assert len(val_labels) == 1  # Only test_0 had a label

    def test_empty_image_dir_is_skipped(self, tmp_path, monkeypatch):
        """A split with no images dir should be skipped."""
        out_dir = tmp_path / "processed"
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', out_dir)

        for split in ['train', 'val', 'test']:
            (out_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (out_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

        pd_dir = tmp_path / "PlantDoc"
        pd_dir.mkdir()
        # Only create train split with no images dir
        (pd_dir / 'train').mkdir()
        # test split doesn't exist at all

        count = prep_module.process_plantdoc(pd_dir)
        assert count == 0


class TestPrintDatasetSummary:
    """Tests for dataset summary printing."""

    def test_summary_does_not_crash(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(prep_module, 'PROCESSED_DIR', tmp_path)
        prep_module.create_directory_structure()
        prep_module.print_dataset_summary()
        captured = capsys.readouterr()
        assert 'DATASET SUMMARY' in captured.out
        assert 'TRAIN' in captured.out
        assert 'Classes' in captured.out
