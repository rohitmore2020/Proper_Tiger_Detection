import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


MODEL_NAME = "facebook/dinov2-small"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()


@torch.inference_mode()
def extract_features(image: Image.Image) -> torch.Tensor:
    """Return a normalized 768-d feature vector (on CPU) for an image."""
    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    outputs = model(**inputs)
    features = outputs.last_hidden_state[:, 0, :]
    features = F.normalize(features, p=2, dim=1)

    return features.squeeze(0).cpu()


def cosine_similarity(
    first: torch.Tensor,
    second: torch.Tensor,
) -> float:
    """Compare two normalized image feature vectors."""
    return F.cosine_similarity(first, second, dim=0).item()
