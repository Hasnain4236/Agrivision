"""
AgriVision - Treatment Recommendation Engine
==============================================
Combines disease detection results with soil data
to provide comprehensive treatment recommendations.
Features:
  - Disease-specific treatment plans
  - Soil-aware fertilizer recommendations
  - Severity-based priority ranking
  - Farmer-friendly language output
"""
import sys
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).parent))
from utils.config import TREATMENT_DB, DEFAULT_TREATMENT


class RecommendationEngine:
    """Generates treatment recommendations by combining vision + soil intelligence."""
    
    def __init__(self):
        self.treatment_db = TREATMENT_DB
        self.default = DEFAULT_TREATMENT
    
    def get_recommendation(
        self,
        disease_name: str,
        confidence: float,
        soil_data: Optional[dict] = None
    ) -> dict:
        """
        Generate a comprehensive treatment recommendation.
        
        Args:
            disease_name: Detected disease class name (e.g., 'Tomato___Early_blight')
            confidence: Detection confidence (0-1)
            soil_data: Optional soil data from GeoEngine
        
        Returns:
            Complete recommendation dictionary
        """
        # Check if healthy
        if 'healthy' in disease_name.lower():
            return self._healthy_recommendation(disease_name, soil_data)
        
        # Get base treatment (try exact name first, then lookup)
        treatment = self.treatment_db.get(disease_name, self.default).copy()
        
        # Enrich with soil-aware advice
        if soil_data:
            treatment = self._enrich_with_soil_data(treatment, soil_data)
        
        # Parse class name (supports both 'Crop___Disease' and 'crop_disease' formats)
        if '___' in disease_name:
            parts = disease_name.split('___', 1)
            crop = parts[0].replace(',_', ', ').replace('_', ' ').title()
            disease = parts[1].replace('_', ' ').title() if len(parts) > 1 else 'Unknown'
        else:
            crop = disease_name.split('_')[0].title()
            disease = ' '.join(disease_name.split('_')[1:]).title()
        
        recommendation = {
            'crop': crop,
            'disease': disease,
            'confidence': round(confidence * 100, 1),
            'severity': treatment.get('severity', 'unknown'),
            'immediate_action': treatment.get('treatment', self.default['treatment']),
            'prevention': treatment.get('prevention', self.default['prevention']),
            'fertilizer': treatment.get('fertilizer', self.default['fertilizer']),
            'soil_specific_advice': treatment.get('soil_advice', None),
            'urgency': self._calculate_urgency(treatment.get('severity', 'unknown'), confidence),
        }
        
        return recommendation
    
    def get_batch_recommendations(self, detections: list, soil_data: Optional[dict] = None) -> dict:
        """
        Generate recommendations for multiple detections from one image.
        
        Args:
            detections: List of detection dicts with 'class_name' and 'confidence'
            soil_data: Optional soil data
        
        Returns:
            Batch recommendation report
        """
        recommendations = []
        diseases_found = []
        healthy_found = []
        
        for det in detections:
            rec = self.get_recommendation(
                det['class_name'],
                det['confidence'],
                soil_data
            )
            
            if 'healthy' in det['class_name'].lower():
                healthy_found.append(rec)
            else:
                diseases_found.append(rec)
                recommendations.append(rec)
        
        # Sort by urgency (critical first)
        urgency_order = {'critical': 0, 'high': 1, 'moderate': 2, 'low': 3}
        recommendations.sort(key=lambda x: urgency_order.get(x.get('urgency', 'low'), 4))
        
        report = {
            'total_detections': len(detections),
            'diseases_found': len(diseases_found),
            'healthy_found': len(healthy_found),
            'overall_status': self._get_overall_status(diseases_found),
            'recommendations': recommendations,
            'general_advice': self._get_general_advice(diseases_found, soil_data),
        }
        
        return report
    
    def _healthy_recommendation(self, class_name: str, soil_data: Optional[dict]) -> dict:
        """Generate recommendation for healthy plants."""
        if '___' in class_name:
            crop = class_name.split('___')[0].replace(',_', ', ').replace('_', ' ').title()
        else:
            crop = class_name.split('_')[0].title()
        
        rec = {
            'crop': crop,
            'disease': 'None - Healthy',
            'confidence': 100.0,
            'severity': 'none',
            'immediate_action': 'No treatment needed. Plant appears healthy! 🌿',
            'prevention': 'Continue good agricultural practices. Monitor regularly.',
            'fertilizer': 'Apply balanced fertilizer based on growth stage.',
            'soil_specific_advice': None,
            'urgency': 'none',
        }
        
        if soil_data:
            recs = soil_data.get('recommendations', {})
            advice = recs.get('fertilizer_advice', [])
            if advice:
                rec['soil_specific_advice'] = advice[0].get('action', '')
        
        return rec
    
    def _enrich_with_soil_data(self, treatment: dict, soil_data: dict) -> dict:
        """Add soil-specific advice to treatment plan."""
        props = soil_data.get('properties', {})
        classification = soil_data.get('classification', {})
        
        soil_advice = []
        
        # pH-specific advice
        ph_data = props.get('ph', {})
        ph = ph_data.get('value', 7.0)
        
        if ph < 5.5:
            soil_advice.append("⚠️ Your soil is acidic. Consider liming before applying fertilizer for better absorption.")
        elif ph > 8.0:
            soil_advice.append("⚠️ Your soil is alkaline. Some nutrients may be locked. Add organic matter.")
        
        # Organic matter advice
        soc_data = props.get('organic_carbon', {})
        soc = soc_data.get('value', 0)
        
        if soc < 10:
            soil_advice.append("🌱 Low organic matter. Add compost to improve soil health and disease resistance.")
        
        # Texture-specific advice
        texture = classification.get('texture', '')
        if 'Sandy' in texture:
            soil_advice.append("💧 Sandy soil dries fast. Water frequently in small amounts with treatment.")
        elif 'Clay' in texture:
            soil_advice.append("💧 Clay soil retains water. Ensure good drainage to prevent fungal spread.")
        
        health = classification.get('health_score') or {}
        if health.get('overall_score', 100) < 50:
            soil_advice.append("⚠️ Soil health is poor. Prioritize soil improvement alongside disease treatment.")
        
        if soil_advice:
            treatment['soil_advice'] = ' | '.join(soil_advice)
        
        return treatment
    
    def _calculate_urgency(self, severity: str, confidence: float) -> str:
        """Calculate treatment urgency based on severity and confidence."""
        if severity == 'critical' and confidence > 0.5:
            return 'critical'
        elif severity in ('critical', 'high') and confidence > 0.3:
            return 'high'
        elif severity in ('high', 'medium'):
            return 'moderate'
        else:
            return 'low'
    
    def _get_overall_status(self, diseases: list) -> str:
        """Determine overall plant health status."""
        if not diseases:
            return '🟢 Healthy - No diseases detected'
        
        severities = [d.get('severity', 'unknown') for d in diseases]
        
        if 'critical' in severities:
            return '🔴 Critical - Immediate action required!'
        elif 'high' in severities:
            return '🟠 Warning - Treatment recommended soon'
        elif 'medium' in severities:
            return '🟡 Caution - Monitor and treat'
        else:
            return '🟢 Low Risk - Minor issues detected'
    
    def _get_general_advice(self, diseases: list, soil_data: Optional[dict]) -> list:
        """Generate general advice based on all findings."""
        advice = []
        
        if diseases:
            advice.append("📸 Take photos weekly to track disease progression.")
            advice.append("🧤 Wash hands and tools after handling infected plants.")
            advice.append("🌿 Remove and destroy severely infected plant parts.")
        
        advice.append("💧 Maintain proper irrigation based on crop needs.")
        advice.append("🔄 Practice crop rotation to prevent disease buildup.")
        
        if soil_data:
            crops = soil_data.get('recommendations', {}).get('suitable_crops', [])
            if crops:
                advice.append(f"🌾 Consider growing these crops for your soil: {', '.join(crops[:5])}")
        
        return advice
    
    def format_for_farmer(self, recommendation: dict) -> str:
        """Format recommendation in simple, farmer-friendly language."""
        lines = []
        
        lines.append(f"🌿 Crop: {recommendation['crop']}")
        lines.append(f"🔬 Condition: {recommendation['disease']}")
        lines.append(f"📊 Confidence: {recommendation['confidence']}%")
        
        urgency = recommendation.get('urgency', 'low')
        urgency_emoji = {'critical': '🔴', 'high': '🟠', 'moderate': '🟡', 'low': '🟢', 'none': '✅'}
        lines.append(f"{urgency_emoji.get(urgency, '❓')} Urgency: {urgency.title()}")
        
        lines.append("\n💊 What to do NOW:")
        lines.append(f"   {recommendation['immediate_action']}")
        
        lines.append("\n🛡️ Prevention:")
        lines.append(f"   {recommendation['prevention']}")
        
        lines.append("\n🧪 Fertilizer:")
        lines.append(f"   {recommendation['fertilizer']}")
        
        if recommendation.get('soil_specific_advice'):
            lines.append("\n🌍 Soil-Specific Advice:")
            lines.append(f"   {recommendation['soil_specific_advice']}")
        
        return '\n'.join(lines)


# ============================================
# MAIN EXECUTION
# ============================================
if __name__ == "__main__":
    print("🌱 AgriVision Recommendation Engine Demo")
    print("=" * 50)
    
    engine = RecommendationEngine()
    
    # Demo: Simulate a detection
    demo_detections = [
        {'class_name': 'Tomato___Early_blight', 'confidence': 0.85},
        {'class_name': 'Tomato___healthy', 'confidence': 0.72},
    ]
    
    # Demo soil data
    demo_soil = {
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
    
    # Get batch recommendations
    report = engine.get_batch_recommendations(demo_detections, demo_soil)
    
    print(f"\n📋 Status: {report['overall_status']}")
    print(f"   Detections: {report['total_detections']}")
    print(f"   Diseases: {report['diseases_found']}")
    print(f"   Healthy: {report['healthy_found']}")
    
    for rec in report['recommendations']:
        print("\n" + "=" * 40)
        print(engine.format_for_farmer(rec))
    
    print("\n\n💡 General Advice:")
    for advice in report['general_advice']:
        print(f"   {advice}")
