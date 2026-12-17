import ast
import json
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

_SESSION: Optional[ort.InferenceSession] = None
_INPUT_NAME: str = ""
_INPUT_H: int = 640
_INPUT_W: int = 640
_CONF_THRES: float = 0.25
_IOU_THRES: float = 0.45
_CLASS_NAMES: Dict[int, str] = {}
_FALLBACK_ON_INVALID_MODEL: bool = True
_MODEL_LOAD_ERROR: str = ""
_ACTIVE_PROVIDER: str = "CPUExecutionProvider"


def _parse_providers(raw: Any) -> List[str]:
    """Parse providers from Python list or YAML/JSON string (from worker_host simple parser)."""
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
        return [p.strip().strip("'\"") for p in text.strip("[]").split(",") if p.strip()]
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


def _build_provider_specs(
    requested: List[str], available: List[str], gpu_device_id: int
) -> List[Any]:
    """Intersect requested providers with available providers preserving priority."""
    avail_set = set(available)
    selected: List[Any] = []
    for p in requested:
        if p not in avail_set:
            continue
        if p in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
            selected.append((p, {"device_id": int(gpu_device_id)}))
        else:
            selected.append(p)
    if not selected:
        selected = ["CPUExecutionProvider"]
    return selected


def _parse_names_metadata(raw_names: str) -> Dict[int, str]:
    """Parse Ultralytics ONNX 'names' metadata string like '{0: \"car\", 1: \"person\"}'."""
    names: Dict[int, str] = {}
    if not raw_names:
        return names
    cleaned = raw_names.strip().strip("{}")
    for part in cleaned.split(","):
        if ":" not in part:
            continue
        k_str, v_str = part.split(":", 1)
        try:
            idx = int(k_str.strip())
            label = v_str.strip().strip("'\"")
            names[idx] = label
        except ValueError:
            continue
    return names


def _letterbox(
    img_rgb: np.ndarray, new_shape: Tuple[int, int] = (640, 640)
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    h, w = img_rgb.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        resized = cv2.resize(img_rgb, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_rgb

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, r, (dw, dh)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def decode_yolo11_seg(
    outputs: List[np.ndarray],
    orig_w: int,
    orig_h: int,
    input_w: int,
    input_h: int,
    ratio: float,
    pad: Tuple[float, float],
    conf_thres: float,
    iou_thres: float,
    class_names: Dict[int, str],
) -> List[Dict[str, Any]]:
    """Decode YOLO-v11-seg ONNX outputs: output0 [1, 4+nc+nm, N], output1 [1, nm, mh, mw]."""
    pred = outputs[0]
    if pred.ndim == 3:
        pred = pred[0]
    # YOLO11 ONNX output0 layout is [4+nc+nm, N] -> transpose to [N, 4+nc+nm]
    pred = pred.T

    protos = outputs[1] if len(outputs) > 1 else None
    if protos is not None and protos.ndim == 4:
        protos = protos[0]  # [nm, mh, mw]
    num_masks = protos.shape[0] if protos is not None else 0

    num_cols = pred.shape[1]
    num_classes = num_cols - 4 - num_masks
    if num_classes <= 0:
        return []

    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4 : 4 + num_classes]
    mask_coeffs = pred[:, 4 + num_classes :] if num_masks > 0 else None

    class_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]

    keep = scores >= conf_thres
    if not np.any(keep):
        return []

    boxes_xywh = boxes_xywh[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]
    if mask_coeffs is not None:
        mask_coeffs = mask_coeffs[keep]

    dw, dh = pad
    cx = (boxes_xywh[:, 0] - dw) / ratio
    cy = (boxes_xywh[:, 1] - dh) / ratio
    bw = boxes_xywh[:, 2] / ratio
    bh = boxes_xywh[:, 3] / ratio
    x1 = np.clip(cx - bw / 2.0, 0, orig_w - 1)
    y1 = np.clip(cy - bh / 2.0, 0, orig_h - 1)
    x2 = np.clip(cx + bw / 2.0, 0, orig_w)
    y2 = np.clip(cy + bh / 2.0, 0, orig_h)

    nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_thres, iou_thres)
    if len(indices) == 0:
        return []
    indices = np.array(indices).flatten()

    detections: List[Dict[str, Any]] = []
    for idx in indices:
        bx = int(round(x1[idx]))
        by = int(round(y1[idx]))
        bw_i = max(1, int(round(x2[idx] - x1[idx])))
        bh_i = max(1, int(round(y2[idx] - y1[idx])))
        cid = int(class_ids[idx])
        score = round(float(scores[idx]), 4)
        label = class_names.get(cid, f"class_{cid}")

        polygon: List[List[int]] = []
        if protos is not None and mask_coeffs is not None:
            nm, mh, mw = protos.shape
            mask_logits = mask_coeffs[idx] @ protos.reshape(nm, -1)
            mask_prob = _sigmoid(mask_logits).reshape(mh, mw)
            mask_in = cv2.resize(mask_prob, (input_w, input_h), interpolation=cv2.INTER_LINEAR)
            top_pad = int(round(dh))
            left_pad = int(round(dw))
            unpad_h = max(1, int(round(orig_h * ratio)))
            unpad_w = max(1, int(round(orig_w * ratio)))
            mask_unpad = mask_in[top_pad : top_pad + unpad_h, left_pad : left_pad + unpad_w]
            if mask_unpad.size > 0:
                mask_orig = cv2.resize(mask_unpad, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                bin_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
                bin_mask[by : by + bh_i, bx : bx + bw_i] = (
                    mask_orig[by : by + bh_i, bx : bx + bw_i] > 0.5
                ).astype(np.uint8)
                contours, _ = cv2.findContours(
                    bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    eps = 0.01 * cv2.arcLength(largest, True)
                    approx = cv2.approxPolyDP(largest, eps, True)
                    polygon = [[int(pt[0][0]), int(pt[0][1])] for pt in approx]

        if not polygon:
            polygon = [
                [bx, by],
                [bx + bw_i, by],
                [bx + bw_i, by + bh_i],
                [bx, by + bh_i],
            ]

        detections.append({
            "class_id": cid,
            "class": label,
            "score": score,
            "bbox": [bx, by, bw_i, bh_i],
            "polygon": polygon,
        })

    return detections


def _fallback_segment(img_rgb: np.ndarray, threshold: int = 80) -> List[Dict[str, Any]]:
    """Deterministic contour segmentation fallback when encrypted ONNX cannot be loaded."""
    gray = img_rgb.mean(axis=2).astype(np.uint8)
    mask = (gray > threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: List[Dict[str, Any]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 25:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        eps = 0.01 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        polygon = [[int(pt[0][0]), int(pt[0][1])] for pt in approx]
        detections.append({
            "class_id": 0,
            "class": "object",
            "score": 0.95,
            "bbox": [int(x), int(y), int(w), int(h)],
            "polygon": polygon,
        })
    return detections


def _create_session_with_fallback(
    model_path: str, provider_specs: List[Any]
) -> Tuple[ort.InferenceSession, str]:
    """Create ONNX Runtime session; on GPU provider failure, fall back to CPUExecutionProvider."""
    try:
        sess = ort.InferenceSession(model_path, providers=provider_specs)
        active_list = sess.get_providers()
        active = active_list[0] if active_list else "CPUExecutionProvider"
        return sess, active
    except Exception as gpu_exc:
        # If GPU provider was requested, try falling back to CPUExecutionProvider
        requested_names = [p[0] if isinstance(p, tuple) else p for p in provider_specs]
        if requested_names != ["CPUExecutionProvider"]:
            print(
                f"[py_inferencer] WARNING: Provider init failed for {requested_names} ({gpu_exc}); "
                f"falling back to CPUExecutionProvider",
                flush=True,
            )
            sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            active_list = sess.get_providers()
            active = active_list[0] if active_list else "CPUExecutionProvider"
            return sess, active
        raise


def init(config: Dict[str, Any]) -> None:
    global _SESSION, _INPUT_NAME, _INPUT_H, _INPUT_W, _CONF_THRES, _IOU_THRES
    global _CLASS_NAMES, _FALLBACK_ON_INVALID_MODEL, _MODEL_LOAD_ERROR, _ACTIVE_PROVIDER

    model_path = str(config.get("model_path", "models/yolov11l_260523_latest_site_model.onnx"))
    _CONF_THRES = float(config.get("conf_thres", 0.25))
    _IOU_THRES = float(config.get("iou_thres", 0.45))
    _FALLBACK_ON_INVALID_MODEL = bool(config.get("fallback_on_invalid_model", True))
    gpu_device_id = int(config.get("gpu_device_id", 0))
    enable_warmup = bool(config.get("enable_warmup", True))
    requested_providers = _parse_providers(
        config.get("providers", ["CUDAExecutionProvider", "CPUExecutionProvider"])
    )

    _SESSION = None
    _MODEL_LOAD_ERROR = ""
    _ACTIVE_PROVIDER = "CPUExecutionProvider"

    if sys.platform == "win32" and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            print(f"[py_inferencer] WARNING: ort.preload_dlls() failed: {exc}", flush=True)

    available_providers = ort.get_available_providers()
    provider_specs = _build_provider_specs(requested_providers, available_providers, gpu_device_id)

    try:
        sess, active_provider = _create_session_with_fallback(model_path, provider_specs)
        _SESSION = sess
        _ACTIVE_PROVIDER = active_provider
        inp = sess.get_inputs()[0]
        _INPUT_NAME = inp.name
        if len(inp.shape) == 4:
            if isinstance(inp.shape[2], int):
                _INPUT_H = inp.shape[2]
            if isinstance(inp.shape[3], int):
                _INPUT_W = inp.shape[3]
        meta_map = sess.get_modelmeta().custom_metadata_map
        _CLASS_NAMES = _parse_names_metadata(meta_map.get("names", ""))

        if enable_warmup:
            t_w0 = time.perf_counter()
            dummy = np.zeros((1, 3, _INPUT_H, _INPUT_W), dtype=np.float32)
            for _ in range(2):
                sess.run(None, {_INPUT_NAME: dummy})
            warmup_ms = round((time.perf_counter() - t_w0) * 1000.0, 2)
        else:
            warmup_ms = 0.0

        print(
            f"[py_inferencer] Loaded ONNX model={model_path} input=({_INPUT_W}x{_INPUT_H}) "
            f"classes={len(_CLASS_NAMES)} active_provider={_ACTIVE_PROVIDER} warmup_ms={warmup_ms}",
            flush=True,
        )
    except Exception as exc:
        _MODEL_LOAD_ERROR = str(exc)
        _ACTIVE_PROVIDER = "fallback_contour_seg"
        if not _FALLBACK_ON_INVALID_MODEL:
            raise
        print(
            f"[py_inferencer] WARNING: Failed to load ONNX '{model_path}' ({exc}); using fallback contour detector",
            flush=True,
        )


def process(
    packet_id: int,
    timestamp_ns: int,
    ptype: str,
    meta: Dict[str, Any],
    raw_bytes: bytes,
) -> Tuple[Dict[str, Any], bytes]:
    t0 = time.perf_counter()

    width = int(meta["width"])
    height = int(meta["height"])
    channels = int(meta.get("channels", 3))
    img_rgb = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, channels))

    if _SESSION is not None:
        padded, ratio, pad = _letterbox(img_rgb[:, :, :3], (_INPUT_H, _INPUT_W))
        blob = padded.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]  # NCHW
        outputs = _SESSION.run(None, {_INPUT_NAME: blob})
        detections = decode_yolo11_seg(
            outputs,
            width,
            height,
            _INPUT_W,
            _INPUT_H,
            ratio,
            pad,
            _CONF_THRES,
            _IOU_THRES,
            _CLASS_NAMES,
        )
        engine = "onnxruntime_yolo11_seg"
    else:
        detections = _fallback_segment(img_rgb[:, :, :3])
        engine = "fallback_contour_seg"

    infer_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    out_meta = dict(meta)
    out_meta["engine"] = engine
    out_meta["active_provider"] = _ACTIVE_PROVIDER
    out_meta["infer_ms"] = infer_ms
    out_meta["detections"] = detections

    # Contract: return raw_bytes completely unmodified
    return out_meta, raw_bytes


def stop() -> None:
    global _SESSION
    _SESSION = None
    print("[py_inferencer] stopped", flush=True)
