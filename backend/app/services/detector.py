from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image


# Quadruped / mammal COCO classes where tigers appear in generic YOLO models
ANIMAL_CLASSES = {
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}


class TigerDetector:
    def __init__(self, model_weight: Optional[str] = None, conf_thresh: float = 0.18):
        self.conf_thresh = conf_thresh
        self.ort_session = None
        self.ort_input_name = None
        self.model = None
        self.is_tiger_only = False

        if model_weight is None:
            for onnx_cand in ("best_yolov8.onnx", "../best_yolov8.onnx"):
                if Path(onnx_cand).exists():
                    import onnxruntime as ort

                    self.ort_session = ort.InferenceSession(
                        onnx_cand, providers=["CPUExecutionProvider"]
                    )
                    self.ort_input_name = self.ort_session.get_inputs()[0].name
                    self.is_tiger_only = True
                    return

            for pt_cand in ("best_yolov8.pt", "../best_yolov8.pt"):
                if Path(pt_cand).exists():
                    model_weight = pt_cand
                    break
            else:
                model_weight = "yolov8n.pt"

        from ultralytics import YOLO

        self.model = YOLO(model_weight)
        self.is_tiger_only = (
            len(self.model.names) == 1
            and str(self.model.names.get(0, "")).lower() == "tiger"
        )

    def _detect_onnx(self, image: Image.Image) -> Tuple[Optional[List[float]], float]:
        """Runs 640x640 letterboxed YOLOv8 ONNX inference without torch/ultralytics."""
        orig_w, orig_h = image.size
        size = 640
        scale = min(size / orig_w, size / orig_h)
        new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
        pad_x = (size - new_w) / 2.0
        pad_y = (size - new_h) / 2.0

        resized = image.convert("RGB").resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        canvas.paste(resized, (int(round(pad_x)), int(round(pad_y))))

        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        inp = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, 640, 640]

        preds = self.ort_session.run(None, {self.ort_input_name: inp})[0][0]  # [5, 8400]
        scores = preds[4]
        best_idx = int(np.argmax(scores))
        best_conf = float(scores[best_idx])
        if best_conf < self.conf_thresh:
            return None, 0.0

        cx, cy, bw, bh = preds[0:4, best_idx]
        x1 = max(0.0, (float(cx - bw / 2.0) - pad_x) / scale)
        y1 = max(0.0, (float(cy - bh / 2.0) - pad_y) / scale)
        x2 = min(float(orig_w), (float(cx + bw / 2.0) - pad_x) / scale)
        y2 = min(float(orig_h), (float(cy + bh / 2.0) - pad_y) / scale)
        return [x1, y1, x2, y2], best_conf

    def detect_and_crop(
        self, image: Image.Image, padding_pct: float = 0.05
    ) -> Tuple[bool, Optional[List[float]], float, Image.Image]:
        """Detects the tiger/animal in the image and returns a padded crop."""
        w, h = image.size
        best_box = None
        best_conf = 0.0

        if self.ort_session is not None:
            best_box, best_conf = self._detect_onnx(image)
        else:
            results = self.model(image, conf=self.conf_thresh, verbose=False)[0]
            boxes = results.boxes
            if boxes is not None and len(boxes) > 0:
                for b in boxes:
                    cls_id = int(b.cls[0].item())
                    conf = float(b.conf[0].item())
                    is_valid = (cls_id == 0) if self.is_tiger_only else (cls_id in ANIMAL_CLASSES)
                    if is_valid and conf > best_conf:
                        best_conf = conf
                        best_box = b.xyxy[0].tolist()

        if best_box is not None:
            x1, y1, x2, y2 = best_box
            pad_w = (x2 - x1) * padding_pct
            pad_h = (y2 - y1) * padding_pct

            x1_pad = max(0, int(x1 - pad_w))
            y1_pad = max(0, int(y1 - pad_h))
            x2_pad = min(w, int(x2 + pad_w))
            y2_pad = min(h, int(y2 + pad_h))

            crop = image.crop((x1_pad, y1_pad, x2_pad, y2_pad))
            bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            return True, bbox, round(best_conf, 3), crop

        return False, [0.0, 0.0, float(w), float(h)], 0.0, image.copy()


_detector_instance: Optional[TigerDetector] = None


def get_detector() -> TigerDetector:
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = TigerDetector()
    return _detector_instance
