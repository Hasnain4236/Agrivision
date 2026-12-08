"""
Build a self-contained Vercel deployment of the AgriVision web app.

    python scripts/build_vercel.py            # -> deploy/agrivision/
    cd deploy/agrivision && vercel deploy --prod

Why a separate folder: the repo's requirements.txt is the full training stack (PyTorch,
geopandas, ...), far over Vercel's 500 MB Python function limit. The deployed app runs the
same trained model exported to ONNX (Yolo_model/best.onnx) on onnxruntime instead; its
predictions match the PyTorch model exactly (see tests/test_onnx_detector.py).

Set the AI key once in the Vercel project (never in these files):
    vercel env add OPENROUTER_API_KEY production
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "deploy" / "agrivision"

# Versions verified locally with the ONNX detector.
REQUIREMENTS = """\
fastapi==0.116.1
python-multipart==0.0.12
pydantic==2.11.7
loguru==0.7.3
python-dotenv==1.2.1
requests==2.32.5
openai==1.91.0
numpy==2.5.5
pillow==13.0.0
onnxruntime==1.22.1
# cv2's bilinear resize is what Ultralytics uses; with it ONNX results match PyTorch exactly
opencv-python-headless==5.1.0.95
"""

ENTRYPOINT = '''\
"""Vercel entrypoint: exposes the AgriVision FastAPI app (web page + API)."""
import os

# Serverless: read-only project dir (data/cache -> /tmp), no PyTorch (use the ONNX model).
os.environ.setdefault("VERCEL", "1")
os.environ.setdefault("AGRIVISION_DATA_DIR", "/tmp/agrivision-data")
os.environ.setdefault("AGRIVISION_BACKEND", "onnx")

from src.api.main import app  # noqa: E402,F401
'''

# bom1 = Mumbai: closest region to the farmers/demo audience (default iad1 is Washington, D.C.).
VERCEL_JSON = """\
{
  "$schema": "https://openapi.vercel.sh/vercel.json",
  "regions": ["bom1"],
  "functions": {
    "app.py": {
      "maxDuration": 120
    }
  }
}
"""


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> int:
    onnx = ROOT / "Yolo_model" / "best.onnx"
    if not onnx.exists():
        print("Yolo_model/best.onnx is missing. Export it first:\n"
              "  python -c \"from ultralytics import YOLO; "
              "YOLO('Yolo_model/best.pt').export(format='onnx', imgsz=640, simplify=True, dynamic=True)\"")
        return 1

    # Fresh build, but keep the Vercel project link (.vercel/) so redeploys update the same project.
    if OUT.exists():
        for child in OUT.iterdir():
            if child.name == ".vercel":
                continue
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    OUT.mkdir(parents=True, exist_ok=True)

    # Backend: the API package, shared utils and the two engines it imports.
    for rel in ["src/__init__.py", "src/03_geo_engine.py", "src/04_recommendation.py"]:
        copy(ROOT / rel, OUT / rel)
    for pkg in ["src/api", "src/utils"]:
        for f in (ROOT / pkg).glob("*.py"):
            copy(f, OUT / pkg / f.name)

    # Frontend (served by FastAPI at / and /static) and the model.
    for name in ["index.html", "app.js", "styles.css"]:
        copy(ROOT / "frontend" / name, OUT / "frontend" / name)
    copy(onnx, OUT / "Yolo_model" / "best.onnx")

    (OUT / "app.py").write_text(ENTRYPOINT, encoding="utf-8")
    (OUT / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (OUT / "vercel.json").write_text(VERCEL_JSON, encoding="utf-8")
    (OUT / ".python-version").write_text("3.12\n", encoding="utf-8")
    (OUT / ".vercelignore").write_text("__pycache__/\n*.pyc\n.env\n", encoding="utf-8")

    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file() and ".vercel" not in f.parts)
    print(f"Built {OUT} ({size / 1e6:.1f} MB before dependencies)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
