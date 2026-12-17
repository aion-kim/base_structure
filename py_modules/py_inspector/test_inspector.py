import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inspector


class TestPyInspector(unittest.TestCase):
    def test_bbox_detection_and_blue_box_draw(self):
        inspector.init({
            "threshold": 80,
            "draw_box": True,
            "box_thickness": 2,
            "box_color": "blue",
        })

        w, h, c = 100, 80, 3
        img = np.full((h, w, c), 25, dtype=np.uint8)
        # Bright object at x=20..49 (w=30), y=15..39 (h=25)
        img[15:40, 20:50, :] = (220, 180, 40)

        meta = {
            "filename": "unit_test.png",
            "width": w,
            "height": h,
            "channels": c,
        }
        out_meta, out_bytes = inspector.process(1, 1000, "image_rgb", meta, img.tobytes())

        self.assertEqual(out_meta["engine"], "python_proxy")
        self.assertEqual(out_meta["bbox"], {"x": 20, "y": 15, "w": 30, "h": 25})
        self.assertGreaterEqual(out_meta["process_ms"], 0.0)
        self.assertEqual(len(out_bytes), w * h * c)

        out_arr = np.frombuffer(out_bytes, dtype=np.uint8).reshape((h, w, c))
        # Top-left corner of bbox should be blue (0, 120, 255)
        self.assertEqual(tuple(out_arr[15, 20]), (0, 120, 255))

        inspector.stop()


if __name__ == "__main__":
    unittest.main()
