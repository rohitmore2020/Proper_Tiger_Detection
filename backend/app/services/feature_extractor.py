from pathlib import Path
import numpy as np
from PIL import Image


_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_ort_session = None
_torch_model = None
_torch_processor = None
_torch_device = None


def _init_backend():
    global _ort_session, _torch_model, _torch_processor, _torch_device
    if _ort_session is not None or _torch_model is not None:
        return

    for onnx_cand in ("dinov2_small.onnx", "../dinov2_small.onnx"):
        if Path(onnx_cand).exists():
            import onnxruntime as ort

            _ort_session = ort.InferenceSession(
                onnx_cand, providers=["CPUExecutionProvider"]
            )
            return

    import torch
    from transformers import AutoImageProcessor, AutoModel

    _torch_device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    _torch_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    _torch_model = AutoModel.from_pretrained("facebook/dinov2-small").to(_torch_device)
    _torch_model.eval()


def extract_features(image: Image.Image) -> np.ndarray:
    """Return an L2-normalized 384-d NumPy feature vector for an image."""
    _init_backend()
    rgb = image.convert("RGB")

    if _ort_session is not None:
        resized = rgb.resize((224, 224), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
        inp = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
        feat = _ort_session.run(None, {"pixel_values": inp})[0][0]
        norm = np.linalg.norm(feat)
        return (feat / norm if norm > 0 else feat).astype(np.float32)

    import torch
    import torch.nn.functional as F

    with torch.inference_mode():
        inputs = _torch_processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(_torch_device) for k, v in inputs.items()}
        outputs = _torch_model(**inputs)
        features = outputs.last_hidden_state[:, 0, :]
        features = F.normalize(features, p=2, dim=1)
        return features.squeeze(0).cpu().numpy().astype(np.float32)


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Compare two normalized image feature vectors."""
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denom == 0.0:
        return 0.0
    return float(np.dot(first, second) / denom)
