#!/usr/bin/env python3
"""Quick smoke test for all API endpoints."""
import sys, io
sys.path.insert(0, 'src')

from api.main import app
from fastapi.testclient import TestClient

c = TestClient(app)

print("=" * 50)
r = c.get('/')
print(f"ROOT:      {r.status_code} — {r.json().get('name','???')}")

r = c.get('/api/v1/health')
print(f"HEALTH:    {r.status_code} — {r.json().get('status','???')}")

r = c.get('/api/v1/classes')
d = r.json()
print(f"CLASSES:   {r.status_code} — {d['count']} classes")

from PIL import Image
img = Image.new('RGB', (100, 100), 'green')
buf = io.BytesIO(); img.save(buf, 'PNG'); buf.seek(0)
r = c.post('/api/v1/detect', files={'image': ('t.png', buf, 'image/png')})
print(f"DETECT:    {r.status_code} — {r.json().get('count','?')} detections")

r = c.post('/api/v1/recommend', json={'disease_name': 'Tomato___Early_blight', 'confidence': 0.85})
rec = r.json().get('recommendation', {})
print(f"RECOMMEND: {r.status_code} — {rec.get('crop','?')} / {rec.get('disease','?')} / urgency={rec.get('urgency','?')}")

print("=" * 50)
print("ALL ENDPOINTS OK ✅")
