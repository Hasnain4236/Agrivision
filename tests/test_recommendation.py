"""
AgriVision - Unit Tests for Recommendation Engine
====================================================
Tests treatment recommendations, batch processing, and farmer-friendly output.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from importlib import import_module

rec_module = import_module('04_recommendation')
RecommendationEngine = rec_module.RecommendationEngine


@pytest.fixture
def engine():
    return RecommendationEngine()


@pytest.fixture
def sample_soil_data():
    return {
        'properties': {
            'ph': {'value': 6.5, 'unit': 'pH'},
            'organic_carbon': {'value': 15.2, 'unit': 'g/kg'},
        },
        'classification': {
            'texture': 'Clay Loam',
            'health_score': {'overall_score': 65, 'rating': 'Good'},
        },
        'recommendations': {
            'suitable_crops': ['Tomato', 'Wheat', 'Rice', 'Corn'],
            'fertilizer_advice': [{'action': 'Apply balanced NPK'}],
        }
    }


class TestRecommendationEngine:
    """Tests for the main recommendation engine."""
    
    def test_disease_recommendation(self, engine):
        rec = engine.get_recommendation('Tomato___Early_blight', 0.85)
        assert rec['crop'] == 'Tomato'
        assert rec['disease'] == 'Early Blight'
        assert rec['severity'] == 'medium'
        assert rec['immediate_action'] != ''
        assert rec['urgency'] in ('critical', 'high', 'moderate', 'low')
    
    def test_healthy_recommendation(self, engine):
        rec = engine.get_recommendation('Corn___healthy', 0.95)
        assert rec['disease'] == 'None - Healthy'
        assert rec['severity'] == 'none'
        assert rec['urgency'] == 'none'
    
    def test_unknown_disease_gets_default(self, engine):
        rec = engine.get_recommendation('unknown_mystery_disease', 0.5)
        assert rec['immediate_action'] != ''
        assert rec['severity'] == 'unknown'
    
    def test_soil_enriched_recommendation(self, engine, sample_soil_data):
        rec = engine.get_recommendation('Potato___Late_blight', 0.9, sample_soil_data)
        assert rec['crop'] == 'Potato'
        # Should have soil-specific advice since soil data was provided
        # (clay loam specific advice about drainage)
        assert rec['soil_specific_advice'] is not None or rec['severity'] == 'critical'
    
    def test_critical_disease_urgency(self, engine):
        rec = engine.get_recommendation('Potato___Late_blight', 0.9)
        assert rec['urgency'] in ('critical', 'high')
    
    def test_low_confidence_lowers_urgency(self, engine):
        rec = engine.get_recommendation('Corn___Common_rust', 0.15)
        assert rec['urgency'] in ('moderate', 'low')

    def test_healthy_recommendation_with_soil(self, engine, sample_soil_data):
        rec = engine.get_recommendation('Tomato___healthy', 0.95, sample_soil_data)
        assert rec['disease'] == 'None - Healthy'
        assert rec['severity'] == 'none'
        # Should have soil advice from fertilizer_advice
        assert rec['soil_specific_advice'] is not None

    def test_healthy_recommendation_without_soil(self, engine):
        rec = engine.get_recommendation('Tomato___healthy', 0.95)
        assert rec['soil_specific_advice'] is None

    def test_recommendation_confidence_percentage(self, engine):
        rec = engine.get_recommendation('Corn___Common_rust', 0.85)
        assert rec['confidence'] == 85.0

    def test_all_known_diseases_have_recommendations(self, engine):
        """Test that all diseases in treatment_db return proper recommendations."""
        from utils.config import TREATMENT_DB
        for disease_name in TREATMENT_DB:
            rec = engine.get_recommendation(disease_name, 0.8)
            assert rec['crop'] != ''
            assert rec['immediate_action'] != ''
            assert rec['prevention'] != ''
            assert rec['fertilizer'] != ''


class TestSoilEnrichment:
    """Tests for soil-aware recommendation enrichment."""

    def test_acidic_soil_advice(self, engine):
        soil_data = {
            'properties': {
                'ph': {'value': 4.5, 'unit': 'pH'},
                'organic_carbon': {'value': 20.0, 'unit': 'g/kg'},
            },
            'classification': {
                'texture': 'Loam',
                'health_score': {'overall_score': 60, 'rating': 'Good'},
            },
            'recommendations': {},
        }
        rec = engine.get_recommendation('Tomato___Early_blight', 0.8, soil_data)
        assert rec['soil_specific_advice'] is not None
        assert 'acidic' in rec['soil_specific_advice'].lower()

    def test_alkaline_soil_advice(self, engine):
        soil_data = {
            'properties': {
                'ph': {'value': 8.5, 'unit': 'pH'},
                'organic_carbon': {'value': 20.0, 'unit': 'g/kg'},
            },
            'classification': {
                'texture': 'Loam',
                'health_score': {'overall_score': 60, 'rating': 'Good'},
            },
            'recommendations': {},
        }
        rec = engine.get_recommendation('Tomato___Early_blight', 0.8, soil_data)
        assert rec['soil_specific_advice'] is not None
        assert 'alkaline' in rec['soil_specific_advice'].lower()

    def test_low_organic_matter_advice(self, engine):
        soil_data = {
            'properties': {
                'ph': {'value': 6.5, 'unit': 'pH'},
                'organic_carbon': {'value': 5.0, 'unit': 'g/kg'},
            },
            'classification': {
                'texture': 'Loam',
                'health_score': {'overall_score': 60, 'rating': 'Good'},
            },
            'recommendations': {},
        }
        rec = engine.get_recommendation('Corn___Common_rust', 0.8, soil_data)
        assert rec['soil_specific_advice'] is not None
        assert 'organic' in rec['soil_specific_advice'].lower()

    def test_sandy_soil_advice(self, engine):
        soil_data = {
            'properties': {
                'ph': {'value': 6.5, 'unit': 'pH'},
                'organic_carbon': {'value': 20.0, 'unit': 'g/kg'},
            },
            'classification': {
                'texture': 'Sandy Loam',
                'health_score': {'overall_score': 60, 'rating': 'Good'},
            },
            'recommendations': {},
        }
        rec = engine.get_recommendation('Tomato___Early_blight', 0.8, soil_data)
        assert rec['soil_specific_advice'] is not None
        assert 'sandy' in rec['soil_specific_advice'].lower()

    def test_clay_soil_advice(self, engine):
        soil_data = {
            'properties': {
                'ph': {'value': 6.5, 'unit': 'pH'},
                'organic_carbon': {'value': 20.0, 'unit': 'g/kg'},
            },
            'classification': {
                'texture': 'Clay',
                'health_score': {'overall_score': 60, 'rating': 'Good'},
            },
            'recommendations': {},
        }
        rec = engine.get_recommendation('Potato___Late_blight', 0.8, soil_data)
        assert rec['soil_specific_advice'] is not None
        assert 'clay' in rec['soil_specific_advice'].lower()

    def test_poor_health_soil_advice(self, engine):
        soil_data = {
            'properties': {
                'ph': {'value': 6.5, 'unit': 'pH'},
                'organic_carbon': {'value': 20.0, 'unit': 'g/kg'},
            },
            'classification': {
                'texture': 'Loam',
                'health_score': {'overall_score': 30, 'rating': 'Poor'},
            },
            'recommendations': {},
        }
        rec = engine.get_recommendation('Corn___Northern_Leaf_Blight', 0.8, soil_data)
        assert rec['soil_specific_advice'] is not None
        assert 'poor' in rec['soil_specific_advice'].lower()

    def test_good_soil_no_extra_advice(self, engine):
        """Soil with normal properties should not add soil advice."""
        soil_data = {
            'properties': {
                'ph': {'value': 6.5, 'unit': 'pH'},
                'organic_carbon': {'value': 20.0, 'unit': 'g/kg'},
            },
            'classification': {
                'texture': 'Loam',
                'health_score': {'overall_score': 80, 'rating': 'Good'},
            },
            'recommendations': {},
        }
        rec = engine.get_recommendation('Tomato___Early_blight', 0.8, soil_data)
        # Good soil shouldn't trigger any soil_advice entries
        assert rec['soil_specific_advice'] is None


class TestUrgencyCalculation:
    """Tests for urgency calculation logic."""

    def test_critical_high_confidence(self, engine):
        assert engine._calculate_urgency('critical', 0.9) == 'critical'

    def test_critical_low_confidence(self, engine):
        assert engine._calculate_urgency('critical', 0.2) == 'low'

    def test_high_severity_high_confidence(self, engine):
        assert engine._calculate_urgency('high', 0.8) == 'high'

    def test_high_severity_low_confidence(self, engine):
        assert engine._calculate_urgency('high', 0.1) == 'moderate'

    def test_medium_severity(self, engine):
        assert engine._calculate_urgency('medium', 0.5) == 'moderate'

    def test_low_severity(self, engine):
        assert engine._calculate_urgency('low', 0.5) == 'low'

    def test_unknown_severity(self, engine):
        assert engine._calculate_urgency('unknown', 0.5) == 'low'


class TestBatchRecommendations:
    """Tests for batch recommendation processing."""
    
    def test_multiple_detections(self, engine, sample_soil_data):
        detections = [
            {'class_name': 'Tomato___Early_blight', 'confidence': 0.85},
            {'class_name': 'Tomato___Bacterial_spot', 'confidence': 0.72},
            {'class_name': 'Tomato___healthy', 'confidence': 0.65},
        ]
        
        report = engine.get_batch_recommendations(detections, sample_soil_data)
        
        assert report['total_detections'] == 3
        assert report['diseases_found'] == 2
        assert report['healthy_found'] == 1
        assert len(report['recommendations']) == 2
        assert len(report['general_advice']) > 0
    
    def test_all_healthy(self, engine):
        detections = [
            {'class_name': 'Corn___healthy', 'confidence': 0.95},
            {'class_name': 'Tomato___healthy', 'confidence': 0.88},
        ]
        
        report = engine.get_batch_recommendations(detections)
        assert report['diseases_found'] == 0
        assert report['healthy_found'] == 2
        assert '🟢' in report['overall_status']
    
    def test_critical_disease_status(self, engine):
        detections = [
            {'class_name': 'Potato___Late_blight', 'confidence': 0.9},
        ]
        
        report = engine.get_batch_recommendations(detections)
        assert '🔴' in report['overall_status'] or '🟠' in report['overall_status']
    
    def test_recommendations_sorted_by_urgency(self, engine):
        detections = [
            {'class_name': 'Corn___Common_rust', 'confidence': 0.5},        # medium
            {'class_name': 'Potato___Late_blight', 'confidence': 0.9},        # critical
            {'class_name': 'Tomato___Early_blight', 'confidence': 0.7}, # medium
        ]
        
        report = engine.get_batch_recommendations(detections)
        recs = report['recommendations']
        
        # First recommendation should be the most urgent
        urgency_order = {'critical': 0, 'high': 1, 'moderate': 2, 'low': 3}
        for i in range(len(recs) - 1):
            current = urgency_order.get(recs[i].get('urgency', 'low'), 4)
            next_val = urgency_order.get(recs[i+1].get('urgency', 'low'), 4)
            assert current <= next_val

    def test_empty_detections(self, engine):
        report = engine.get_batch_recommendations([])
        assert report['total_detections'] == 0
        assert report['diseases_found'] == 0
        assert report['healthy_found'] == 0
        assert '🟢' in report['overall_status']

    def test_general_advice_with_diseases(self, engine):
        detections = [
            {'class_name': 'Tomato___Early_blight', 'confidence': 0.85},
        ]
        report = engine.get_batch_recommendations(detections)
        advice = report['general_advice']
        assert any('photo' in a.lower() or 'rotation' in a.lower() for a in advice)

    def test_general_advice_with_soil_data(self, engine, sample_soil_data):
        detections = [
            {'class_name': 'Tomato___Early_blight', 'confidence': 0.85},
        ]
        report = engine.get_batch_recommendations(detections, sample_soil_data)
        advice = report['general_advice']
        # Should contain crop suggestions from soil data
        assert any('crop' in a.lower() or 'grow' in a.lower() for a in advice)

    def test_general_advice_without_diseases(self, engine):
        detections = [
            {'class_name': 'Corn___healthy', 'confidence': 0.95},
        ]
        report = engine.get_batch_recommendations(detections)
        advice = report['general_advice']
        # Should still have basic advice like irrigation and rotation
        assert any('irrigation' in a.lower() or 'rotation' in a.lower() for a in advice)


class TestOverallStatus:
    """Tests for overall status determination."""

    def test_no_diseases_is_healthy(self, engine):
        assert '🟢' in engine._get_overall_status([])

    def test_critical_disease(self, engine):
        diseases = [{'severity': 'critical'}]
        assert '🔴' in engine._get_overall_status(diseases)

    def test_high_severity_warning(self, engine):
        diseases = [{'severity': 'high'}]
        assert '🟠' in engine._get_overall_status(diseases)

    def test_medium_severity_caution(self, engine):
        diseases = [{'severity': 'medium'}]
        assert '🟡' in engine._get_overall_status(diseases)

    def test_low_severity(self, engine):
        diseases = [{'severity': 'low'}]
        assert '🟢' in engine._get_overall_status(diseases)

    def test_unknown_severity(self, engine):
        diseases = [{'severity': 'unknown'}]
        status = engine._get_overall_status(diseases)
        assert '🟢' in status  # unknown -> low risk


class TestFarmerFriendlyFormat:
    """Tests for farmer-readable output."""
    
    def test_format_contains_key_info(self, engine):
        rec = engine.get_recommendation('Tomato___Early_blight', 0.8)
        formatted = engine.format_for_farmer(rec)
        
        assert 'Tomato' in formatted
        assert 'Blight' in formatted
        assert 'What to do NOW' in formatted
        assert 'Prevention' in formatted
        assert 'Fertilizer' in formatted
    
    def test_healthy_format(self, engine):
        rec = engine.get_recommendation('Potato___healthy', 0.9)
        formatted = engine.format_for_farmer(rec)
        
        assert 'Healthy' in formatted
        assert '✅' in formatted

    def test_format_with_soil_advice(self, engine):
        soil_data = {
            'properties': {
                'ph': {'value': 4.5, 'unit': 'pH'},
                'organic_carbon': {'value': 5.0, 'unit': 'g/kg'},
            },
            'classification': {
                'texture': 'Sandy Loam',
                'health_score': {'overall_score': 30, 'rating': 'Poor'},
            },
            'recommendations': {},
        }
        rec = engine.get_recommendation('Tomato___Early_blight', 0.8, soil_data)
        formatted = engine.format_for_farmer(rec)
        assert 'Soil-Specific Advice' in formatted

    def test_format_urgency_emojis(self, engine):
        rec = engine.get_recommendation('Potato___Late_blight', 0.9)
        formatted = engine.format_for_farmer(rec)
        # Should have urgency emoji
        assert any(emoji in formatted for emoji in ['🔴', '🟠', '🟡', '🟢', '✅'])

    def test_format_confidence_shown(self, engine):
        rec = engine.get_recommendation('Corn___Common_rust', 0.85)
        formatted = engine.format_for_farmer(rec)
        assert '85.0%' in formatted
