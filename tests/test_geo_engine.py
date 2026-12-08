"""
AgriVision - Unit Tests for Geo Engine
========================================
Tests soil data retrieval, caching, classification, and recommendations.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from importlib import import_module

geo_module = import_module('03_geo_engine')
GeoEngine = geo_module.GeoEngine
SoilDatabase = geo_module.SoilDatabase


@pytest.fixture
def temp_db(tmp_path):
    """Create a temporary soil database."""
    return SoilDatabase(db_path=str(tmp_path / "test_soil.db"))


@pytest.fixture
def engine(tmp_path):
    """Create a GeoEngine with temporary cache."""
    eng = GeoEngine()
    eng.cache = SoilDatabase(db_path=str(tmp_path / "test_soil.db"))
    return eng


class TestSoilDatabase:
    """Tests for the local soil cache database."""
    
    def test_save_and_retrieve(self, temp_db):
        data = {'ph': 6.5, 'clay': 30}
        temp_db.save(30.15, 71.52, data)
        
        retrieved = temp_db.get(30.15, 71.52)
        assert retrieved is not None
        assert retrieved['ph'] == 6.5
    
    def test_cache_miss(self, temp_db):
        result = temp_db.get(0.0, 0.0)
        assert result is None
    
    def test_coordinate_rounding(self, temp_db):
        data = {'test': True}
        temp_db.save(30.15678, 71.52345, data)
        
        # Should match with rounding to 3 decimals
        retrieved = temp_db.get(30.157, 71.523)
        assert retrieved is not None
    
    def test_cache_expiry(self, temp_db):
        data = {'test': True}
        temp_db.save(10.0, 20.0, data)
        
        # Should be valid (max_age_hours=720 default = 30 days)
        retrieved = temp_db.get(10.0, 20.0, max_age_hours=720)
        assert retrieved is not None
        
        # Should be "expired" if max_age is 0
        retrieved = temp_db.get(10.0, 20.0, max_age_hours=0)
        assert retrieved is None
    
    def test_overwrite_existing(self, temp_db):
        temp_db.save(10.0, 20.0, {'version': 1})
        temp_db.save(10.0, 20.0, {'version': 2})
        
        retrieved = temp_db.get(10.0, 20.0)
        assert retrieved['version'] == 2

    def test_multiple_locations(self, temp_db):
        temp_db.save(10.0, 20.0, {'loc': 'A'})
        temp_db.save(30.0, 40.0, {'loc': 'B'})
        temp_db.save(50.0, 60.0, {'loc': 'C'})
        
        assert temp_db.get(10.0, 20.0)['loc'] == 'A'
        assert temp_db.get(30.0, 40.0)['loc'] == 'B'
        assert temp_db.get(50.0, 60.0)['loc'] == 'C'

    def test_complex_data_round_trip(self, temp_db):
        data = {
            'properties': {'clay': 25, 'sand': 40},
            'classification': {'texture': 'Loam'},
            'nested': {'a': [1, 2, 3]},
        }
        temp_db.save(10.0, 20.0, data)
        retrieved = temp_db.get(10.0, 20.0)
        assert retrieved['properties']['clay'] == 25
        assert retrieved['nested']['a'] == [1, 2, 3]

    def test_db_file_created(self, tmp_path):
        db_path = str(tmp_path / "new_soil.db")
        SoilDatabase(db_path=db_path)
        assert Path(db_path).exists()


class TestGeoEngine:
    """Tests for the main geospatial engine."""
    
    def test_invalid_coordinates_raises(self, engine):
        with pytest.raises(ValueError):
            engine.get_soil_data(100, 0)  # lat > 90
        
        with pytest.raises(ValueError):
            engine.get_soil_data(0, 200)  # lon > 180
    
    def test_recommend_crops_neutral_ph(self, engine):
        crops = engine._recommend_crops(ph=6.5, texture='Loam', soc=15)
        assert len(crops) > 0
        assert isinstance(crops, list)
    
    def test_recommend_crops_alkaline(self, engine):
        crops = engine._recommend_crops(ph=8.5, texture='Clay', soc=10)
        assert len(crops) > 0

    def test_recommend_crops_mildly_alkaline(self, engine):
        """Test pH range 7.0 < ph <= 8.0 branch."""
        crops = engine._recommend_crops(ph=7.5, texture='Loam', soc=15)
        assert 'Wheat' in crops
        assert 'Barley' in crops
        assert 'Cotton' in crops
    
    def test_recommend_crops_acidic(self, engine):
        crops = engine._recommend_crops(ph=5.0, texture='Sandy Loam', soc=8)
        assert len(crops) > 0
    
    def test_recommend_crops_no_duplicates(self, engine):
        crops = engine._recommend_crops(ph=6.5, texture='Clay Loam', soc=15)
        assert len(crops) == len(set(crops))
    
    def test_recommend_crops_max_8(self, engine):
        crops = engine._recommend_crops(ph=6.5, texture='Loam', soc=20)
        assert len(crops) <= 8
    
    def test_fertilizer_advice_acidic(self, engine):
        advice = engine._get_fertilizer_advice(ph=4.5, soc=5, nitrogen=0.3)
        issues = [a['issue'] for a in advice]
        assert 'Acidic soil' in issues
    
    def test_fertilizer_advice_alkaline(self, engine):
        advice = engine._get_fertilizer_advice(ph=8.5, soc=15, nitrogen=1.0)
        issues = [a['issue'] for a in advice]
        assert 'Alkaline soil' in issues
    
    def test_fertilizer_advice_low_organic(self, engine):
        advice = engine._get_fertilizer_advice(ph=7.0, soc=5, nitrogen=1.0)
        issues = [a['issue'] for a in advice]
        assert 'Low organic carbon' in issues
    
    def test_fertilizer_advice_low_nitrogen(self, engine):
        advice = engine._get_fertilizer_advice(ph=7.0, soc=20, nitrogen=0.2)
        issues = [a['issue'] for a in advice]
        assert 'Low nitrogen' in issues
    
    def test_fertilizer_advice_good_soil(self, engine):
        advice = engine._get_fertilizer_advice(ph=6.5, soc=25, nitrogen=1.5)
        assert any('good condition' in a['issue'] for a in advice)
    
    def test_fallback_data_structure(self, engine):
        data = engine._get_fallback_data(30.0, 70.0)
        assert 'location' in data
        assert 'properties' in data
        assert 'recommendations' in data
        assert data['location']['latitude'] == 30.0
        assert data['depth'] == '0-5cm'
        # New multi-source fallback delegates to regional DB or global average,
        # so we get real properties and health scores
        assert 'classification' in data
        assert 'texture' in data['classification']
    
    def test_fallback_data_no_region(self, engine):
        """Test fallback for coordinates not in any region (ocean, Antarctica etc)."""
        data = engine._get_fallback_data(0.0, 0.0)  # middle of ocean
        assert data['location']['latitude'] == 0.0
        assert 'Global Average' in data.get('source', '')
        assert 'note' in data
    
    def test_process_soil_data_structure(self, engine):
        """Test processing with a mock SoilGrids response."""
        mock_response = {
            'properties': {
                'layers': [
                    {'name': 'clay', 'depths': [{'values': {'mean': 250}}]},
                    {'name': 'sand', 'depths': [{'values': {'mean': 400}}]},
                    {'name': 'silt', 'depths': [{'values': {'mean': 350}}]},
                    {'name': 'phh2o', 'depths': [{'values': {'mean': 65}}]},
                    {'name': 'soc', 'depths': [{'values': {'mean': 150}}]},
                    {'name': 'nitrogen', 'depths': [{'values': {'mean': 100}}]},
                    {'name': 'bdod', 'depths': [{'values': {'mean': 140}}]},
                ]
            }
        }
        
        result = engine._process_soil_data(mock_response, 30.0, 70.0)
        
        assert result['location']['latitude'] == 30.0
        assert 'clay' in result['properties']
        assert 'sand' in result['properties']
        assert 'ph' in result['properties']
        assert result['properties']['clay']['value'] == 25.0  # 250/10
        assert result['properties']['ph']['value'] == 6.5     # 65/10
        assert result['classification']['texture'] != ''
        assert len(result['recommendations']['suitable_crops']) > 0

    def test_recommend_crops_sandy_texture(self, engine):
        crops = engine._recommend_crops(ph=6.5, texture='Sandy', soc=15)
        # Sandy soil should not recommend Rice, but should have Groundnut etc
        assert 'Rice' not in crops

    def test_recommend_crops_clay_texture(self, engine):
        crops = engine._recommend_crops(ph=6.5, texture='Clay', soc=15)
        assert 'Rice' in crops or 'Sugarcane' in crops

    def test_recommend_crops_very_acidic(self, engine):
        crops = engine._recommend_crops(ph=4.8, texture='Loam', soc=15)
        assert 'Tea' in crops or 'Blueberry' in crops

    def test_fertilizer_advice_moderate_organic(self, engine):
        advice = engine._get_fertilizer_advice(ph=6.5, soc=15, nitrogen=1.0)
        issues = [a['issue'] for a in advice]
        assert 'Moderate organic carbon' in issues

    def test_process_soil_data_empty_layers(self, engine):
        """Test processing with empty layers."""
        mock_response = {
            'properties': {
                'layers': []
            }
        }
        result = engine._process_soil_data(mock_response, 30.0, 70.0)
        assert result['location']['latitude'] == 30.0
        assert 'properties' in result

    def test_process_soil_data_missing_mean(self, engine):
        """Test processing with missing mean values."""
        mock_response = {
            'properties': {
                'layers': [
                    {'name': 'clay', 'depths': [{'values': {}}]},
                ]
            }
        }
        result = engine._process_soil_data(mock_response, 30.0, 70.0)
        assert 'properties' in result

    def test_process_soil_data_malformed_layers(self, engine):
        """Test processing with malformed data that triggers KeyError/IndexError."""
        # depths is a list but with unexpected structure — trigger IndexError
        mock_response = {
            'properties': {
                'layers': [
                    {'name': 'clay', 'depths': []},  # empty depths list
                ]
            }
        }
        result = engine._process_soil_data(mock_response, 30.0, 70.0)
        assert result['location']['latitude'] == 30.0

    def test_process_soil_data_none_layers_key(self, engine):
        """Test processing with completely missing properties key."""
        mock_response = {}  # No 'properties' key at all
        result = engine._process_soil_data(mock_response, 30.0, 70.0)
        assert result['location']['latitude'] == 30.0

    def test_process_soil_data_result_source(self, engine):
        """Test that source field is set correctly."""
        mock_response = {
            'properties': {
                'layers': [
                    {'name': 'clay', 'depths': [{'values': {'mean': 250}}]},
                    {'name': 'sand', 'depths': [{'values': {'mean': 400}}]},
                    {'name': 'silt', 'depths': [{'values': {'mean': 350}}]},
                    {'name': 'phh2o', 'depths': [{'values': {'mean': 65}}]},
                    {'name': 'soc', 'depths': [{'values': {'mean': 150}}]},
                    {'name': 'nitrogen', 'depths': [{'values': {'mean': 100}}]},
                    {'name': 'bdod', 'depths': [{'values': {'mean': 140}}]},
                ]
            }
        }
        result = engine._process_soil_data(mock_response, 30.0, 70.0)
        assert result['source'] == 'ISRIC SoilGrids 2.0'
        assert result['depth'] == '0-5cm'

    def test_fallback_data_has_note(self, engine):
        data = engine._get_fallback_data(30.0, 70.0)
        assert 'note' in data or 'source' in data

    def test_get_soil_data_uses_cache(self, engine):
        """Test that cached data is returned if available."""
        # Pre-populate cache
        cached_data = {
            'location': {'latitude': 30.0, 'longitude': 70.0},
            'properties': {'clay': {'value': 25.0, 'unit': '%'}},
            'classification': {'texture': 'Loam', 'health_score': {}},
            'recommendations': {'suitable_crops': [], 'fertilizer_advice': []},
            'source': 'cached',
            'depth': '0-5cm',
        }
        engine.cache.save(30.0, 70.0, cached_data)
        
        result = engine.get_soil_data(30.0, 70.0, use_cache=True)
        assert result['source'] == 'cached'

    def test_get_soil_data_bypass_cache(self, engine):
        """Test that cache can be bypassed."""
        cached_data = {
            'location': {'latitude': 30.0, 'longitude': 70.0},
            'source': 'cached',
        }
        engine.cache.save(30.0, 70.0, cached_data)
        
        # When bypassing cache, it should try to fetch from API
        # (which will fail and fall through to regional/global)
        with patch.object(engine, '_fetch_soilgrids', return_value=None):
            with patch.object(engine, '_fetch_soilgrids_classification', return_value=None):
                result = engine.get_soil_data(30.0, 70.0, use_cache=False)
                assert result['source'] != 'cached'

    def test_fetch_soilgrids_success(self, engine):
        """Test successful SoilGrids API fetch."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {'properties': {'layers': []}}
        
        with patch('requests.get', return_value=mock_response):
            result = engine._fetch_soilgrids(30.0, 70.0)
            assert result is not None

    def test_fetch_soilgrids_404(self, engine):
        """Test SoilGrids API returning 404 (ocean/ice)."""
        mock_response = MagicMock()
        mock_response.status_code = 404
        
        with patch('requests.get', return_value=mock_response):
            result = engine._fetch_soilgrids(30.0, 70.0)
            assert result is None

    def test_fetch_soilgrids_server_error(self, engine):
        """Test SoilGrids API returning 500."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        
        with patch('requests.get', return_value=mock_response):
            result = engine._fetch_soilgrids(30.0, 70.0)
            assert result is None

    def test_fetch_soilgrids_connection_error(self, engine):
        """Test SoilGrids API connection error (offline)."""
        import requests
        with patch('requests.get', side_effect=requests.exceptions.ConnectionError):
            result = engine._fetch_soilgrids(30.0, 70.0)
            assert result is None

    def test_fetch_soilgrids_timeout(self, engine):
        """Test SoilGrids API timeout."""
        import requests
        with patch('requests.get', side_effect=requests.exceptions.Timeout):
            result = engine._fetch_soilgrids(30.0, 70.0)
            assert result is None

    def test_fetch_soilgrids_generic_exception(self, engine):
        """Test SoilGrids API generic exception."""
        with patch('requests.get', side_effect=Exception("Unknown error")):
            result = engine._fetch_soilgrids(30.0, 70.0)
            assert result is None

    def test_get_soil_data_with_api_fetch(self, engine):
        """Test get_soil_data with mocked API response."""
        mock_api_response = {
            'properties': {
                'layers': [
                    {'name': 'clay', 'depths': [{'values': {'mean': 300}}]},
                    {'name': 'sand', 'depths': [{'values': {'mean': 350}}]},
                    {'name': 'silt', 'depths': [{'values': {'mean': 350}}]},
                    {'name': 'phh2o', 'depths': [{'values': {'mean': 70}}]},
                    {'name': 'soc', 'depths': [{'values': {'mean': 200}}]},
                    {'name': 'nitrogen', 'depths': [{'values': {'mean': 150}}]},
                    {'name': 'bdod', 'depths': [{'values': {'mean': 130}}]},
                ]
            }
        }
        
        with patch.object(engine, '_fetch_soilgrids', return_value=mock_api_response):
            result = engine.get_soil_data(30.0, 70.0, use_cache=False)
            assert result['source'] == 'ISRIC SoilGrids 2.0'
            assert 'clay' in result['properties']
            # Check it was cached
            cached = engine.cache.get(30.0, 70.0)
            assert cached is not None

    def test_get_soil_data_api_failure_returns_fallback(self, engine):
        """Test that API failure returns regional/global fallback data (not cached empty)."""
        with patch.object(engine, '_fetch_soilgrids', return_value=None):
            with patch.object(engine, '_fetch_soilgrids_classification', return_value=None):
                result = engine.get_soil_data(30.0, 70.0, use_cache=False)
                # (30.0, 70.0) is in Punjab-Sindh region, so regional estimate is used
                assert 'Regional Estimate' in result.get('source', '') or 'Global Average' in result.get('source', '')
                assert len(result.get('properties', {})) > 0

    def test_get_soil_summary(self, engine):
        """Test human-readable soil summary."""
        mock_data = {
            'properties': {
                'clay': {'value': 25.0, 'unit': '%'},
                'ph': {'value': 6.5, 'unit': 'pH'},
            },
            'classification': {
                'texture': 'Loam',
                'health_score': {'overall_score': 72, 'rating': 'Good'},
            },
            'recommendations': {
                'suitable_crops': ['Wheat', 'Rice', 'Corn'],
                'fertilizer_advice': [],
            },
            'source': 'test',
            'depth': '0-5cm',
        }
        
        with patch.object(engine, 'get_soil_data', return_value=mock_data):
            summary = engine.get_soil_summary(30.0, 70.0)
            assert '30.0' in summary
            assert 'Loam' in summary
            assert '72' in summary
            assert 'Wheat' in summary

    def test_get_soil_summary_empty_data(self, engine):
        """Test summary with minimal/empty data."""
        mock_data = {
            'properties': {},
            'classification': {
                'texture': 'Unknown',
                'health_score': {},
            },
            'recommendations': {
                'suitable_crops': [],
                'fertilizer_advice': [],
            },
            'source': 'test',
            'depth': '0-5cm',
        }
        
        with patch.object(engine, 'get_soil_data', return_value=mock_data):
            summary = engine.get_soil_summary(30.0, 70.0)
            assert '30.0' in summary
            assert 'Unknown' in summary

    def test_invalid_lat_negative(self, engine):
        with pytest.raises(ValueError):
            engine.get_soil_data(-100, 0)

    def test_invalid_lon_negative(self, engine):
        with pytest.raises(ValueError):
            engine.get_soil_data(0, -200)


class TestMultiSourceFailover:
    """Tests for the new multi-source data retrieval system."""

    def test_has_valid_values_good_data(self, engine):
        raw = {
            'properties': {
                'layers': [
                    {'name': 'clay', 'depths': [{'values': {'mean': 250}}]},
                    {'name': 'sand', 'depths': [{'values': {'mean': 400}}]},
                    {'name': 'phh2o', 'depths': [{'values': {'mean': 65}}]},
                ]
            }
        }
        assert engine._has_valid_values(raw) is True

    def test_has_valid_values_all_null(self, engine):
        raw = {
            'properties': {
                'layers': [
                    {'name': 'clay', 'depths': [{'values': {'mean': None}}]},
                    {'name': 'sand', 'depths': [{'values': {'mean': None}}]},
                    {'name': 'phh2o', 'depths': [{'values': {'mean': None}}]},
                ]
            }
        }
        assert engine._has_valid_values(raw) is False

    def test_has_valid_values_one_valid(self, engine):
        """Only 1 valid property — needs at least 2."""
        raw = {
            'properties': {
                'layers': [
                    {'name': 'clay', 'depths': [{'values': {'mean': 250}}]},
                    {'name': 'sand', 'depths': [{'values': {'mean': None}}]},
                ]
            }
        }
        assert engine._has_valid_values(raw) is False

    def test_has_valid_values_empty(self, engine):
        assert engine._has_valid_values({}) is False
        assert engine._has_valid_values({'properties': {}}) is False

    def test_lookup_wrb_exact_match(self, engine):
        result = engine._lookup_wrb('Cambisols')
        assert result is not None
        assert 'clay' in result

    def test_lookup_wrb_partial_match(self, engine):
        result = engine._lookup_wrb('Haplic Cambisols')
        assert result is not None

    def test_lookup_wrb_no_match(self, engine):
        result = engine._lookup_wrb('XyzSoilType')
        assert result is None

    def test_lookup_wrb_empty(self, engine):
        assert engine._lookup_wrb('') is None
        assert engine._lookup_wrb(None) is None

    def test_blend_wrb_estimates_list_format(self, engine):
        """Test blending with real SoilGrids format: list of [name, prob] pairs."""
        probabilities = [
            ["Cambisols", 50],
            ["Regosols", 30],
            ["Leptosols", 20],
        ]
        result = engine._blend_wrb_estimates(probabilities)
        assert result is not None
        assert 'clay' in result
        assert 'phh2o' in result
        # Blended values should be between the individual estimates
        assert 100 <= result['clay'] <= 400

    def test_blend_wrb_estimates_dict_format(self, engine):
        """Test blending with dict format for compatibility."""
        probabilities = [
            {"name": "Cambisols", "probability": 60},
            {"name": "Vertisols", "probability": 40},
        ]
        result = engine._blend_wrb_estimates(probabilities)
        assert result is not None
        assert 'clay' in result

    def test_blend_wrb_estimates_unknown_classes(self, engine):
        probabilities = [["UnknownSoilType", 100]]
        result = engine._blend_wrb_estimates(probabilities)
        assert result is None

    def test_blend_wrb_estimates_empty(self, engine):
        assert engine._blend_wrb_estimates([]) is None

    def test_blend_wrb_estimates_zero_probabilities(self, engine):
        probabilities = [["Cambisols", 0], ["Vertisols", 0]]
        result = engine._blend_wrb_estimates(probabilities)
        assert result is None

    def test_process_wrb_classification_real_format(self, engine):
        """Test with real SoilGrids classification response structure."""
        wrb_data = {
            "wrb_class_name": "Cambisols",
            "wrb_class_value": 6,
            "wrb_class_probability": [
                ["Cambisols", 22],
                ["Regosols", 18],
                ["Leptosols", 14],
            ]
        }
        result = engine._process_wrb_classification(wrb_data)
        assert result is not None
        assert 'clay' in result

    def test_process_wrb_classification_no_probabilities(self, engine):
        """Falls back to direct class lookup."""
        wrb_data = {
            "wrb_class_name": "Ferralsols",
            "wrb_class_probability": [],
        }
        result = engine._process_wrb_classification(wrb_data)
        assert result is not None
        assert result['clay'] == 500  # Ferralsols value

    def test_process_wrb_classification_unknown_class(self, engine):
        wrb_data = {
            "wrb_class_name": "CompletelyUnknown",
            "wrb_class_probability": [],
        }
        result = engine._process_wrb_classification(wrb_data)
        assert result is None

    def test_get_regional_estimate_india(self, engine):
        """Test that Indo-Gangetic Plain matches for Delhi-ish coordinates."""
        result = engine._get_regional_estimate(28.6, 77.2)
        assert result is not None
        name, props = result
        assert 'Indo-Gangetic' in name or 'Eastern India' in name
        assert 'clay' in props

    def test_get_regional_estimate_us_midwest(self, engine):
        result = engine._get_regional_estimate(41.0, -89.0)
        assert result is not None
        name, props = result
        assert 'Midwest' in name or 'Corn Belt' in name

    def test_get_regional_estimate_ocean(self, engine):
        """No region should match for middle of Pacific Ocean."""
        result = engine._get_regional_estimate(0.0, -150.0)
        assert result is None

    def test_get_regional_estimate_punjab(self, engine):
        result = engine._get_regional_estimate(30.0, 72.0)
        assert result is not None
        name, _ = result
        assert 'Punjab' in name

    def test_estimates_to_raw_format(self, engine):
        """Test conversion of flat estimates to SoilGrids-like nested format."""
        props = {'clay': 250, 'sand': 400, 'phh2o': 65}
        raw = engine._estimates_to_raw_format(props)
        assert 'properties' in raw
        layers = raw['properties']['layers']
        assert len(layers) == 3
        names = [l['name'] for l in layers]
        assert 'clay' in names
        # Verify the mean value is preserved
        for layer in layers:
            if layer['name'] == 'clay':
                assert layer['depths'][0]['values']['mean'] == 250

    def test_multi_source_failover_source2_wrb(self, engine):
        """Test that when source 1 returns null values, source 2 (WRB) is tried."""
        null_response = {
            'properties': {
                'layers': [
                    {'name': 'clay', 'depths': [{'values': {'mean': None}}]},
                    {'name': 'sand', 'depths': [{'values': {'mean': None}}]},
                ]
            }
        }
        wrb_response = {
            "wrb_class_name": "Cambisols",
            "wrb_class_value": 6,
            "wrb_class_probability": [["Cambisols", 50], ["Regosols", 50]],
        }
        with patch.object(engine, '_fetch_soilgrids', return_value=null_response):
            with patch.object(engine, '_fetch_soilgrids_classification', return_value=wrb_response):
                result = engine.get_soil_data(30.0, 70.0, use_cache=False)
                assert 'WRB Classification' in result['source']
                assert len(result['properties']) > 0

    def test_multi_source_failover_source3_regional(self, engine):
        """Test that when sources 1 and 2 fail, source 3 (regional) is used."""
        with patch.object(engine, '_fetch_soilgrids', return_value=None):
            with patch.object(engine, '_fetch_soilgrids_classification', return_value=None):
                # (28.6, 77.2) = Delhi, in Indo-Gangetic Plain
                result = engine.get_soil_data(28.6, 77.2, use_cache=False)
                assert 'Regional Estimate' in result['source']
                assert len(result['properties']) > 0

    def test_multi_source_failover_source4_global(self, engine):
        """Test that when all sources fail and no region matches, global average is used."""
        with patch.object(engine, '_fetch_soilgrids', return_value=None):
            with patch.object(engine, '_fetch_soilgrids_classification', return_value=None):
                # (0.0, -150.0) = Pacific Ocean, no regional match
                result = engine.get_soil_data(0.0, -150.0, use_cache=False)
                assert 'Global Average' in result['source']
                assert 'note' in result
                assert len(result['properties']) > 0

    def test_fetch_soilgrids_classification_success(self, engine):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "wrb_class_name": "Cambisols",
            "wrb_class_probability": [["Cambisols", 40]],
        }
        with patch('requests.get', return_value=mock_response):
            result = engine._fetch_soilgrids_classification(30.0, 70.0)
            assert result is not None
            assert result['wrb_class_name'] == 'Cambisols'

    def test_fetch_soilgrids_classification_failure(self, engine):
        mock_response = MagicMock()
        mock_response.status_code = 500
        with patch('requests.get', return_value=mock_response):
            result = engine._fetch_soilgrids_classification(30.0, 70.0)
            assert result is None

    def test_fetch_soilgrids_classification_exception(self, engine):
        with patch('requests.get', side_effect=Exception("Network error")):
            result = engine._fetch_soilgrids_classification(30.0, 70.0)
            assert result is None

    def test_process_soil_data_custom_source(self, engine):
        """Test that source parameter is passed through."""
        mock_response = {
            'properties': {
                'layers': [
                    {'name': 'clay', 'depths': [{'values': {'mean': 250}}]},
                    {'name': 'sand', 'depths': [{'values': {'mean': 400}}]},
                    {'name': 'silt', 'depths': [{'values': {'mean': 350}}]},
                    {'name': 'phh2o', 'depths': [{'values': {'mean': 65}}]},
                    {'name': 'soc', 'depths': [{'values': {'mean': 150}}]},
                    {'name': 'nitrogen', 'depths': [{'values': {'mean': 100}}]},
                    {'name': 'bdod', 'depths': [{'values': {'mean': 140}}]},
                ]
            }
        }
        result = engine._process_soil_data(mock_response, 30.0, 70.0, source='Test Source')
        assert result['source'] == 'Test Source'
