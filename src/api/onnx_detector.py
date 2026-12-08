"""
AgriVision - Lightweight ONNX detector
=======================================
Runs the trained YOLO11n disease model (exported to ONNX) with onnxruntime + numpy,
without PyTorch/Ultralytics. PyTorch alone is >700 MB, which does not fit serverless
hosts such as Vercel (500 MB limit); onnxruntime + numpy is ~80 MB.

It returns results shaped like Ultralytics' (`result.boxes`, `box.cls[0]`, `box.conf[0]`,
`box.xyxy[0]`), so the API code works with either backend.

Pre/post-processing mirrors Ultralytics' predict(): letterbox to 640x640 with gray (114)
padding, RGB /255, then confidence filter, class-aware NMS and rescale to the original image.

Export the model with:
    python -c "from ultralytics import YOLO; YOLO('Yolo_model/best.pt').export(format='onnx', imgsz=640, simplify=True)"
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

_MAX_WH = 7680       # class offset for class-aware NMS (same as Ultralytics)
_MAX_DET = 300
_MAX_NMS = 30000


@dataclass
class _Box:
    cls: np.ndarray    # shape (1,)
    conf: np.ndarray   # shape (1,)
    xyxy: np.ndarray   # shape (1, 4)


@dataclass
class _Result:
    boxes: list[_Box]


def _resize(arr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Bilinear resize like cv2.INTER_LINEAR (what Ultralytics uses). Falls back to PIL."""
    try:
        import cv2
        return cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        return np.asarray(Image.fromarray(arr).resize((new_w, new_h), Image.BILINEAR))


def _letterbox(img: Image.Image, size: int, stride: int = 32, rect: bool = True
               ) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Ultralytics LetterBox: keep aspect ratio, pad with gray 114.

    rect=True (dynamic-shape model) pads only up to a multiple of `stride`, exactly like
    Ultralytics does for .pt models, e.g. a 4:3 photo becomes 640x480, not 640x640.
    Matching this matters: square padding shifted confidences by up to ~35 points.
    """
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    gain = min(size / h, size / w)
    new_w, new_h = round(w * gain), round(h * gain)
    dw, dh = size - new_w, size - new_h
    if rect:
        dw, dh = dw % stride, dh % stride
    dw, dh = dw / 2, dh / 2
    if (w, h) != (new_w, new_h):
        arr = _resize(arr, new_w, new_h)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    arr = np.pad(arr, ((top, bottom), (left, right), (0, 0)), constant_values=114)
    return arr.astype(np.float32), gain, (left, top)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    """Greedy NMS on xyxy boxes; returns kept indices, highest score first."""
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-7)
        order = rest[iou <= iou_thres]
    return keep


def postprocess(pred: np.ndarray, conf_thres: float, iou_thres: float,
                gain: float, pad: tuple[float, float], orig_size: tuple[int, int]) -> list[_Box]:
    """Turn raw output (4+nc, N) into boxes on the original image."""
    pred = pred.T                                  # (N, 4+nc)
    scores_all = pred[:, 4:]
    cls = scores_all.argmax(1)
    conf = scores_all[np.arange(len(cls)), cls]
    mask = conf > conf_thres
    if not mask.any():
        return []
    xywh, cls, conf = pred[mask, :4], cls[mask], conf[mask]
    if len(conf) > _MAX_NMS:
        top = conf.argsort()[::-1][:_MAX_NMS]
        xywh, cls, conf = xywh[top], cls[top], conf[top]
    xyxy = np.empty_like(xywh)
    xyxy[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    xyxy[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    xyxy[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    xyxy[:, 3] = xywh[:, 1] + xywh[:, 3] / 2

    keep = _nms(xyxy + (cls[:, None] * _MAX_WH), conf, iou_thres)[:_MAX_DET]

    w, h = orig_size
    out = []
    for i in keep:
        b = xyxy[i].copy()
        b[[0, 2]] = ((b[[0, 2]] - pad[0]) / gain).clip(0, w)
        b[[1, 3]] = ((b[[1, 3]] - pad[1]) / gain).clip(0, h)
        out.append(_Box(cls=np.array([int(cls[i])]), conf=np.array([float(conf[i])]), xyxy=b[None, :]))
    return out


class OnnxYolo:
    """Callable like an Ultralytics YOLO model: model(img, conf=..., iou=...) -> [result]."""

    def __init__(self, path: str | Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(meta["names"]) if "names" in meta else {}
        self.stride = int(meta.get("stride", 32))
        # Dynamic export (shape ['batch', 3, 'height', 'width']) allows rectangular inputs.
        self.rect = not isinstance(inp.shape[2], int)
        self.imgsz = int(ast.literal_eval(meta.get("imgsz", "[640, 640]"))[0]) if self.rect else int(inp.shape[2])

    def __call__(self, img: Image.Image, conf: float = 0.25, iou: float = 0.45, **_) -> list[_Result]:
        img = img.convert("RGB")
        arr, gain, pad = _letterbox(img, self.imgsz, self.stride, self.rect)
        x = (arr / 255.0).transpose(2, 0, 1)[None].astype(np.float32)
        pred = self.session.run(None, {self.input_name: x})[0][0]
        return [_Result(boxes=postprocess(pred, conf, iou, gain, pad, img.size))]
