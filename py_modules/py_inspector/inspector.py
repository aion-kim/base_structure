import time
from typing import Any, Dict, Tuple

import numpy as np

_THRESHOLD = 80
_DRAW_BOX = True
_BOX_THICKNESS = 3
_BOX_COLOR = (0, 120, 255)  # Blue (visually distinct from C++ green)


def init(config: Dict[str, Any]) -> None:
    global _THRESHOLD, _DRAW_BOX, _BOX_THICKNESS, _BOX_COLOR
    _THRESHOLD = int(config.get("threshold", 80))
    _DRAW_BOX = bool(config.get("draw_box", True))
    _BOX_THICKNESS = int(config.get("box_thickness", 3))
    color_name = str(config.get("box_color", "blue")).lower()
    if color_name == "yellow":
        _BOX_COLOR = (255, 220, 0)
    elif color_name == "red":
        _BOX_COLOR = (255, 0, 0)
    else:
        _BOX_COLOR = (0, 120, 255)
    print(f"[py_inspector] initialized threshold={_THRESHOLD} color={_BOX_COLOR}", flush=True)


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

    img = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, channels)).copy()

    # Mean intensity across RGB channels
    lum = img[:, :, :3].mean(axis=2)
    ys, xs = np.where(lum > _THRESHOLD)

    if xs.size > 0 and ys.size > 0:
        bx = int(xs.min())
        by = int(ys.min())
        bw = int(xs.max() - bx + 1)
        bh = int(ys.max() - by + 1)
        bbox = {"x": bx, "y": by, "w": bw, "h": bh}

        if _DRAW_BOX:
            x0 = max(0, bx)
            y0 = max(0, by)
            x1 = min(width - 1, bx + bw - 1)
            y1 = min(height - 1, by + bh - 1)
            r, g, b = _BOX_COLOR
            for t in range(_BOX_THICKNESS):
                tx0 = min(x0 + t, x1)
                tx1 = max(x1 - t, x0)
                ty0 = min(y0 + t, y1)
                ty1 = max(y1 - t, y0)
                img[ty0, tx0 : tx1 + 1, :3] = (r, g, b)
                img[ty1, tx0 : tx1 + 1, :3] = (r, g, b)
                img[ty0 : ty1 + 1, tx0, :3] = (r, g, b)
                img[ty0 : ty1 + 1, tx1, :3] = (r, g, b)
    else:
        bbox = {"x": 0, "y": 0, "w": 0, "h": 0}

    process_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    out_meta = dict(meta)
    out_meta["engine"] = "python_proxy"
    out_meta["bbox"] = bbox
    out_meta["process_ms"] = process_ms

    return out_meta, img.tobytes()


def stop() -> None:
    print("[py_inspector] stopped", flush=True)
