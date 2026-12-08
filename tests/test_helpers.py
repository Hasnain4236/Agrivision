"""
AgriVision - Unit Tests for Utility Helpers
=============================================
Tests soil classification, health scoring, detection formatting, etc.
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.helpers import (
    calculate_iou,
    classify_soil_texture,
    ensure_dir,
    format_detection_result,
    get_image_files,
    get_soil_health_score,
    timer,
)


class TestSoilTextureClassification:
    """Tests for USDA soil texture triangle classification."""
    
    def test_clay(self):
        assert classify_soil_texture(50, 20, 30) == "Clay"
    
    def test_sandy_clay(self):
        assert classify_soil_texture(42, 50, 8) == "Sandy Clay"
    
    def test_silty_clay(self):
        assert classify_soil_texture(45, 5, 50) == "Silty Clay"
    
    def test_clay_loam(self):
        assert classify_soil_texture(30, 30, 40) == "Clay Loam"
    
    def test_sandy_loam(self):
        assert classify_soil_texture(10, 65, 25) == "Sandy Loam"
    
    def test_silt_loam(self):
        assert classify_soil_texture(15, 20, 65) == "Silt Loam"
    
    def test_sand(self):
        assert classify_soil_texture(3, 90, 7) == "Sand"
    
    def test_loamy_sand(self):
        assert classify_soil_texture(5, 75, 20) == "Loamy Sand"
    
    def test_loam(self):
        assert classify_soil_texture(20, 40, 40) == "Loam"
    
    def test_silt(self):
        assert classify_soil_texture(8, 5, 87) == "Silt"

    def test_silty_clay_loam(self):
        assert classify_soil_texture(30, 10, 60) == "Silty Clay Loam"

    def test_sandy_clay_loam(self):
        assert classify_soil_texture(28, 55, 17) == "Sandy Clay Loam"

    def test_sandy_loam_low_clay(self):
        """Low clay, moderate sand -> Sandy Loam."""
        assert classify_soil_texture(5, 60, 35) == "Sandy Loam"

    def test_boundary_clay_40(self):
        """Exactly at clay=40 boundary."""
        assert classify_soil_texture(40, 20, 40) in ("Clay", "Sandy Clay", "Silty Clay")


class TestSoilHealthScore:
    """Tests for soil health scoring system."""
    
    def test_excellent_soil(self):
        result = get_soil_health_score(ph=6.5, soc=25, clay=33, sand=33)
        assert result['rating'] == 'Excellent'
        assert result['overall_score'] >= 80
    
    def test_poor_soil(self):
        result = get_soil_health_score(ph=4.0, soc=2, clay=5, sand=90)
        assert result['rating'] == 'Poor'
        assert result['overall_score'] < 40
    
    def test_optimal_ph_scores_100(self):
        result = get_soil_health_score(ph=7.0, soc=20, clay=33, sand=33)
        assert result['ph_score'] == 100
    
    def test_acidic_ph_scores_lower(self):
        result = get_soil_health_score(ph=4.5, soc=20, clay=33, sand=33)
        assert result['ph_score'] == 25
    
    def test_score_has_all_components(self):
        result = get_soil_health_score(ph=6.5, soc=15, clay=30, sand=40)
        assert 'overall_score' in result
        assert 'ph_score' in result
        assert 'organic_carbon_score' in result
        assert 'texture_score' in result
        assert 'rating' in result
    
    def test_score_range(self):
        result = get_soil_health_score(ph=6.5, soc=15, clay=30, sand=40)
        assert 0 <= result['overall_score'] <= 100

    def test_slightly_acidic_ph_scores_75(self):
        result = get_soil_health_score(ph=5.8, soc=20, clay=33, sand=33)
        assert result['ph_score'] == 75

    def test_slightly_alkaline_ph_scores_75(self):
        result = get_soil_health_score(ph=7.8, soc=20, clay=33, sand=33)
        assert result['ph_score'] == 75

    def test_moderately_acidic_ph_scores_50(self):
        result = get_soil_health_score(ph=5.2, soc=20, clay=33, sand=33)
        assert result['ph_score'] == 50

    def test_moderately_alkaline_ph_scores_50(self):
        result = get_soil_health_score(ph=8.3, soc=20, clay=33, sand=33)
        assert result['ph_score'] == 50

    def test_fair_rating(self):
        result = get_soil_health_score(ph=5.0, soc=10, clay=20, sand=60)
        assert result['rating'] in ('Fair', 'Good', 'Poor')

    def test_high_soc_score_capped_at_100(self):
        result = get_soil_health_score(ph=6.5, soc=50, clay=33, sand=33)
        assert result['organic_carbon_score'] == 100.0

    def test_zero_soc_score(self):
        result = get_soil_health_score(ph=6.5, soc=0, clay=33, sand=33)
        assert result['organic_carbon_score'] == 0.0


class TestCalculateIOU:
    """Tests for Intersection over Union calculation."""
    
    def test_identical_boxes(self):
        box = [0, 0, 100, 100]
        assert calculate_iou(box, box) == 1.0
    
    def test_no_overlap(self):
        box1 = [0, 0, 50, 50]
        box2 = [60, 60, 100, 100]
        assert calculate_iou(box1, box2) == 0.0
    
    def test_partial_overlap(self):
        box1 = [0, 0, 100, 100]
        box2 = [50, 50, 150, 150]
        iou = calculate_iou(box1, box2)
        assert 0 < iou < 1
        # Intersection is 50*50 = 2500
        # Union is 10000 + 10000 - 2500 = 17500
        assert abs(iou - 2500/17500) < 0.001
    
    def test_one_inside_other(self):
        box1 = [0, 0, 100, 100]
        box2 = [25, 25, 75, 75]
        iou = calculate_iou(box1, box2)
        assert 0 < iou < 1

    def test_zero_area_boxes(self):
        """Zero-area boxes should return 0 IoU."""
        box1 = [50, 50, 50, 50]  # zero area
        box2 = [0, 0, 100, 100]
        assert calculate_iou(box1, box2) == 0.0

    def test_touching_boxes(self):
        """Boxes that share an edge but no area."""
        box1 = [0, 0, 50, 50]
        box2 = [50, 0, 100, 50]
        assert calculate_iou(box1, box2) == 0.0


class TestFormatDetectionResult:
    """Tests for detection result formatting."""
    
    def test_disease_detection(self):
        result = format_detection_result('Tomato___Early_blight', 0.85, [10, 20, 200, 300])
        assert result['crop'] == 'Tomato'
        assert result['condition'] == 'Early Blight'
        assert result['is_healthy'] is False
        assert result['confidence'] == 85.0
    
    def test_healthy_detection(self):
        result = format_detection_result('Corn___healthy', 0.92, [0, 0, 640, 640])
        assert result['crop'] == 'Corn'
        assert result['is_healthy'] is True
        assert result['confidence'] == 92.0
    
    def test_bounding_box_format(self):
        result = format_detection_result('Potato___Late_blight', 0.75, [10.5, 20.3, 200.7, 300.1])
        bbox = result['bounding_box']
        assert 'x1' in bbox and 'y1' in bbox
        assert 'x2' in bbox and 'y2' in bbox
    
    def test_confidence_percentage(self):
        result = format_detection_result('Corn___Common_rust', 1.0, [0, 0, 100, 100])
        assert result['confidence'] == 100.0
        
        result = format_detection_result('Corn___Common_rust', 0.0, [0, 0, 100, 100])
        assert result['confidence'] == 0.0

    def test_multi_word_disease(self):
        result = format_detection_result('Tomato___Septoria_leaf_spot', 0.7, [0, 0, 100, 100])
        assert result['crop'] == 'Tomato'
        assert result['condition'] == 'Septoria Leaf Spot'

    def test_bounding_box_values_rounded(self):
        result = format_detection_result('Corn___Common_rust', 0.5, [10.123456, 20.789012, 300.456789, 400.123456])
        bbox = result['bounding_box']
        assert bbox['x1'] == 10.12
        assert bbox['y1'] == 20.79

    def test_legacy_format_still_works(self):
        """Legacy underscore format should still parse correctly."""
        result = format_detection_result('tomato_early_blight', 0.85, [10, 20, 200, 300])
        assert result['crop'] == 'Tomato'
        assert result['condition'] == 'Early Blight'
        assert result['is_healthy'] is False

    def test_pepper_bell_class(self):
        """Pepper,_bell format with comma should parse correctly."""
        result = format_detection_result('Pepper,_bell___Bacterial_spot', 0.8, [0, 0, 100, 100])
        assert 'Pepper' in result['crop']
        assert result['condition'] == 'Bacterial Spot'

    def test_orange_hlb(self):
        result = format_detection_result('Orange___Haunglongbing_(Citrus_greening)', 0.9, [0, 0, 100, 100])
        assert result['crop'] == 'Orange'
        assert 'Haunglongbing' in result['condition']
        assert result['is_healthy'] is False


class TestEnsureDir:
    """Tests for directory creation utility."""
    
    def test_creates_directory(self, tmp_path):
        new_dir = tmp_path / "test_dir" / "nested"
        result = ensure_dir(new_dir)
        assert result.exists()
        assert result.is_dir()
    
    def test_existing_directory(self, tmp_path):
        result = ensure_dir(tmp_path)
        assert result.exists()

    def test_returns_path_object(self, tmp_path):
        result = ensure_dir(tmp_path / "new_dir")
        assert isinstance(result, Path)

    def test_deeply_nested_directory(self, tmp_path):
        deep = tmp_path / "a" / "b" / "c" / "d"
        result = ensure_dir(deep)
        assert result.exists()


class TestGetImageFiles:
    """Tests for image file discovery."""
    
    def test_finds_jpg_files(self, tmp_path):
        (tmp_path / "image1.jpg").touch()
        (tmp_path / "image2.png").touch()
        (tmp_path / "readme.txt").touch()
        
        files = get_image_files(tmp_path)
        assert len(files) == 2
    
    def test_empty_directory(self, tmp_path):
        files = get_image_files(tmp_path)
        assert len(files) == 0
    
    def test_nested_files(self, tmp_path):
        nested = tmp_path / "subdir"
        nested.mkdir()
        (nested / "deep_image.jpeg").touch()
        
        files = get_image_files(tmp_path)
        assert len(files) == 1

    def test_finds_webp_files(self, tmp_path):
        (tmp_path / "image.webp").touch()
        files = get_image_files(tmp_path)
        assert len(files) == 1

    def test_finds_bmp_files(self, tmp_path):
        (tmp_path / "image.bmp").touch()
        files = get_image_files(tmp_path)
        assert len(files) == 1

    def test_custom_extensions(self, tmp_path):
        (tmp_path / "file.tiff").touch()
        (tmp_path / "file.jpg").touch()
        files = get_image_files(tmp_path, extensions=('.tiff',))
        assert len(files) == 1


class TestTimerDecorator:
    """Tests for the timer decorator."""

    def test_timer_returns_result(self):
        @timer
        def add(a, b):
            return a + b
        
        assert add(2, 3) == 5

    def test_timer_works_with_kwargs(self):
        @timer
        def greet(name="World"):
            return f"Hello, {name}!"
        
        assert greet(name="Farmer") == "Hello, Farmer!"
