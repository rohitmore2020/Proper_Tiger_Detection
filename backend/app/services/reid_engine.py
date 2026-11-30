import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from app.services.detector import get_detector
from app.services.feature_extractor import extract_features, cosine_similarity


def extract_color_hist(image: Image.Image) -> Tuple[torch.Tensor, float]:
    """Extracts L2-normalized Saturation+Value histogram and RGB warmth (R-B) for coat color."""
    rgb = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.float32)
    warmth = float((rgb[:, :, 0] - rgb[:, :, 2]).mean())
    hsv = np.asarray(image.convert("RGB").resize((64, 64)).convert("HSV"), dtype=np.float32)
    s_hist, _ = np.histogram(hsv[:, :, 1], bins=16, range=(0, 256))
    v_hist, _ = np.histogram(hsv[:, :, 2], bins=8, range=(0, 256))
    vec = np.concatenate([s_hist, v_hist]).astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return torch.from_numpy(vec), warmth


class ReIdentificationEngine:
    """Gallery-based individual tiger re-identification engine using DINOv2 embeddings."""

    def __init__(
        self,
        metadata_path: str = "dataset/metadata.json",
        reference_dir: str = "dataset/reference",
        similarity_threshold: float = 0.72,
    ):
        self.metadata_path = Path(metadata_path)
        if not self.metadata_path.exists():
            # Support execution from backend/ root
            self.metadata_path = Path("../dataset/metadata.json")

        self.reference_dir = Path(reference_dir)
        if not self.reference_dir.exists():
            self.reference_dir = Path("../dataset/reference")

        self.similarity_threshold = similarity_threshold
        self.cache_path = self.metadata_path.parent / "gallery_cache.pt"
        self.gallery_embeddings: Dict[str, torch.Tensor] = {}
        self.gallery_color_hists: Dict[str, torch.Tensor] = {}
        self.gallery_warmths: Dict[str, List[float]] = {}
        self.gallery_info: Dict[str, dict] = {}
        self._load_gallery()

    def _save_cache(self, detector_mode: str):
        """Persists cropped gallery embeddings and color histograms to disk."""
        torch.save(
            {
                "version": "v2_coat_warmth",
                "detector_mode": detector_mode,
                "identities": self.gallery_info,
                "embeddings": {k: v.cpu() for k, v in self.gallery_embeddings.items()},
                "color_hists": {k: v.cpu() for k, v in self.gallery_color_hists.items()},
                "warmths": self.gallery_warmths,
            },
            self.cache_path,
        )

    def _load_gallery(self):
        """Index cropped gallery images from metadata (with disk cache)."""
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")

        with open(self.metadata_path, "r") as f:
            data = json.load(f)

        self.gallery_info = data.get("identities", {})
        detector = get_detector()
        detector_mode = "tiger_only" if detector.is_tiger_only else "coco"

        if self.cache_path.exists():
            try:
                cached = torch.load(self.cache_path, map_location="cpu", weights_only=False)
                if (
                    cached.get("version") == "v2_coat_warmth"
                    and cached.get("detector_mode") == detector_mode
                    and cached.get("identities") == self.gallery_info
                ):
                    self.gallery_embeddings = cached["embeddings"]
                    self.gallery_color_hists = cached["color_hists"]
                    self.gallery_warmths = cached["warmths"]
                    return
            except Exception:
                pass

        for tiger_id, info in self.gallery_info.items():
            embeddings_list = []
            color_list = []
            warmth_list = []
            for img_name in info.get("gallery_images", []):
                img_file = self.reference_dir / img_name
                if img_file.exists():
                    with Image.open(img_file) as img:
                        _, _, _, crop = detector.detect_and_crop(img.convert("RGB"))
                        emb = extract_features(crop)
                        c_hist, warmth = extract_color_hist(crop)
                        embeddings_list.append(emb)
                        color_list.append(c_hist.to(emb.device))
                        warmth_list.append(warmth)

            if embeddings_list:
                # Store all gallery embeddings for this tiger
                # [N_images, 384]
                self.gallery_embeddings[tiger_id] = torch.stack(embeddings_list)
                self.gallery_color_hists[tiger_id] = torch.stack(color_list)
                self.gallery_warmths[tiger_id] = warmth_list

        self._save_cache(detector_mode)

    def identify(
        self, crop_image: Image.Image, top_k: int = 3
    ) -> Dict:
        """Matches a tiger crop against the gallery embeddings.

        Returns match decision, best identity, confidence score, and candidate ranks.
        """
        query_emb = extract_features(crop_image)  # [384]
        q_hist, q_warmth = extract_color_hist(crop_image)
        query_color = q_hist.to(query_emb.device)  # [24]
        query_is_white = q_warmth < 9.0

        scores_by_tiger: List[Dict] = []

        for tiger_id, emb_matrix in self.gallery_embeddings.items():
            # Blend DINOv2 stripe/shape similarity (85%) with coat-color similarity (15%)
            dino_sims = torch.mv(emb_matrix, query_emb)  # [N_images]
            color_matrix = self.gallery_color_hists[tiger_id]
            color_sims = torch.mv(color_matrix, query_color)  # [N_images]
            sims = 0.85 * dino_sims + 0.15 * color_sims

            # Penalize white-coat vs orange-coat mismatches cleanly
            g_warmths = self.gallery_warmths.get(tiger_id, [])
            for idx, gw in enumerate(g_warmths):
                gal_is_white = gw < 9.0
                if query_is_white != gal_is_white:
                    sims[idx] = sims[idx] * 0.75

            best_sim, best_idx = torch.max(sims, dim=0)
            score = float(best_sim.item())
            
            ref_images = self.gallery_info[tiger_id]["gallery_images"]
            best_ref_img = ref_images[best_idx.item()] if best_idx.item() < len(ref_images) else ref_images[0]

            scores_by_tiger.append({
                "tiger_id": tiger_id,
                "name": self.gallery_info[tiger_id].get("name", tiger_id),
                "similarity_score": round(score, 4),
                "reference_image": best_ref_img,
            })

        # Sort descending by similarity
        scores_by_tiger.sort(key=lambda x: x["similarity_score"], reverse=True)

        if not scores_by_tiger:
            return {
                "matched_id": "Unknown",
                "name": "Unknown Tiger",
                "similarity_score": 0.0,
                "is_known": False,
                "reference_image": None,
                "top_candidates": [],
            }

        top_match = scores_by_tiger[0]
        is_known = top_match["similarity_score"] >= self.similarity_threshold

        return {
            "matched_id": top_match["tiger_id"] if is_known else "Unknown",
            "name": top_match["name"] if is_known else "Unknown Tiger",
            "similarity_score": top_match["similarity_score"],
            "is_known": is_known,
            "reference_image": top_match["reference_image"],
            "top_candidates": scores_by_tiger[:top_k],
        }

    def enroll_new_tiger(
        self, crop_image: Image.Image, name: Optional[str] = None
    ) -> Dict:
        """Registers a new tiger identity in metadata.json and indexes it in memory."""
        existing_nums = []
        for k in self.gallery_info.keys():
            if k.startswith("TIGER_"):
                try:
                    existing_nums.append(int(k.split("_")[1]))
                except (IndexError, ValueError):
                    pass
        next_num = max(existing_nums, default=0) + 1
        tiger_id = f"TIGER_{next_num:02d}"
        tiger_name = (name or "").strip() or f"Bengal Tiger #{next_num:02d}"

        ref_filename = f"enrolled_{tiger_id.lower()}.jpg"
        ref_path = self.reference_dir / ref_filename
        crop_image.convert("RGB").save(ref_path, format="JPEG", quality=95)

        emb = extract_features(crop_image)
        c_hist, warmth = extract_color_hist(crop_image)
        self.gallery_embeddings[tiger_id] = emb.unsqueeze(0)
        self.gallery_color_hists[tiger_id] = c_hist.to(emb.device).unsqueeze(0)
        self.gallery_warmths[tiger_id] = [warmth]
        self.gallery_info[tiger_id] = {
            "name": tiger_name,
            "gallery_images": [ref_filename],
            "sample_reference": ref_filename,
        }

        with open(self.metadata_path, "r") as f:
            data = json.load(f)
        data.setdefault("identities", {})[tiger_id] = self.gallery_info[tiger_id]
        with open(self.metadata_path, "w") as f:
            json.dump(data, f, indent=2)

        detector = get_detector()
        self._save_cache("tiger_only" if detector.is_tiger_only else "coco")

        return {
            "tiger_id": tiger_id,
            "name": tiger_name,
            "reference_image": ref_filename,
            "image_count": 1,
        }

    def add_image_to_tiger(self, tiger_id: str, crop_image: Image.Image) -> Dict:
        """Appends a new reference photo to an existing tiger identity."""
        if tiger_id not in self.gallery_info:
            raise KeyError(f"Unknown tiger_id: {tiger_id}")

        existing = self.gallery_info[tiger_id].get("gallery_images", [])
        idx = len(existing) + 1
        ref_filename = f"ref_{tiger_id.lower()}_{idx}.jpg"
        while (self.reference_dir / ref_filename).exists():
            idx += 1
            ref_filename = f"ref_{tiger_id.lower()}_{idx}.jpg"

        ref_path = self.reference_dir / ref_filename
        crop_image.convert("RGB").save(ref_path, format="JPEG", quality=95)

        emb = extract_features(crop_image)
        c_hist, warmth = extract_color_hist(crop_image)
        color = c_hist.to(emb.device)
        if tiger_id in self.gallery_embeddings:
            self.gallery_embeddings[tiger_id] = torch.cat(
                [self.gallery_embeddings[tiger_id], emb.unsqueeze(0)], dim=0
            )
            self.gallery_color_hists[tiger_id] = torch.cat(
                [self.gallery_color_hists[tiger_id], color.unsqueeze(0)], dim=0
            )
            self.gallery_warmths.setdefault(tiger_id, []).append(warmth)
        else:
            self.gallery_embeddings[tiger_id] = emb.unsqueeze(0)
            self.gallery_color_hists[tiger_id] = color.unsqueeze(0)
            self.gallery_warmths[tiger_id] = [warmth]

        existing.append(ref_filename)
        self.gallery_info[tiger_id]["gallery_images"] = existing

        with open(self.metadata_path, "r") as f:
            data = json.load(f)
        data.setdefault("identities", {})[tiger_id] = self.gallery_info[tiger_id]
        with open(self.metadata_path, "w") as f:
            json.dump(data, f, indent=2)

        detector = get_detector()
        self._save_cache("tiger_only" if detector.is_tiger_only else "coco")

        return {
            "tiger_id": tiger_id,
            "reference_image": ref_filename,
            "image_count": len(existing),
        }


# Global engine instance
_engine_instance: Optional[ReIdentificationEngine] = None


def get_reid_engine() -> ReIdentificationEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = ReIdentificationEngine()
    return _engine_instance
