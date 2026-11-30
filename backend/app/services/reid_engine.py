import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from app.services.detector import get_detector
from app.services.feature_extractor import extract_features, cosine_similarity


def extract_coat_profile(image: Image.Image) -> Tuple[float, float]:
    """Returns (orange_pct, white_pct) from the center 60% of the tiger crop."""
    rgb_full = image.convert("RGB")
    w, h = rgb_full.size
    center = rgb_full.crop((int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8))).resize((64, 64))
    arr = np.asarray(center, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    orange_pct = float(((r > g + 10) & (r > b + 25)).mean()) * 100.0
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    white_pct = float((((max_c - min_c) < 35) & (r > 120)).mean()) * 100.0
    return orange_pct, white_pct


def is_white_coat(orange_pct: float, white_pct: float) -> bool:
    return orange_pct < 3.0 and white_pct >= 18.0


def is_orange_coat(orange_pct: float) -> bool:
    return orange_pct >= 15.0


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
        self.gallery_coats: Dict[str, List[Tuple[float, float]]] = {}
        self.gallery_img_names: Dict[str, List[str]] = {}
        self.gallery_flanks: Dict[str, List[str]] = {}
        self.gallery_info: Dict[str, dict] = {}
        self._load_gallery()

    def _save_cache(self, detector_mode: str):
        """Persists gallery embeddings, coat profiles, and flanks to disk."""
        torch.save(
            {
                "version": "v6_dinov2_small_mps_flank",
                "detector_mode": detector_mode,
                "identities": self.gallery_info,
                "embeddings": {k: v.cpu() for k, v in self.gallery_embeddings.items()},
                "coats": self.gallery_coats,
                "img_names": self.gallery_img_names,
                "flanks": self.gallery_flanks,
            },
            self.cache_path,
        )

    def _load_gallery(self):
        """Index gallery images (both cropped & full-frame) from metadata with disk cache."""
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
                    cached.get("version") == "v6_dinov2_small_mps_flank"
                    and cached.get("detector_mode") == detector_mode
                    and cached.get("identities") == self.gallery_info
                ):
                    self.gallery_embeddings = cached["embeddings"]
                    self.gallery_coats = cached["coats"]
                    self.gallery_img_names = cached["img_names"]
                    self.gallery_flanks = cached.get("flanks", {})
                    return
            except Exception:
                pass

        for tiger_id, info in self.gallery_info.items():
            embeddings_list = []
            coat_list = []
            name_list = []
            flank_list = []
            flank_map = info.get("flanks", {})
            for img_name in info.get("gallery_images", []):
                img_file = self.reference_dir / img_name
                if img_file.exists():
                    img_flank = flank_map.get(img_name, "any")
                    with Image.open(img_file) as img:
                        rgb = img.convert("RGB")
                        detected, _, _, crop = detector.detect_and_crop(rgb)
                        emb_target = crop if detected else rgb
                        embeddings_list.append(extract_features(emb_target))
                        coat_list.append(extract_coat_profile(emb_target))
                        name_list.append(img_name)
                        flank_list.append(img_flank)
                        if detected:
                            embeddings_list.append(extract_features(rgb))
                            coat_list.append(extract_coat_profile(rgb))
                            name_list.append(img_name)
                            flank_list.append(img_flank)

            if embeddings_list:
                self.gallery_embeddings[tiger_id] = torch.stack(embeddings_list)
                self.gallery_coats[tiger_id] = coat_list
                self.gallery_img_names[tiger_id] = name_list
                self.gallery_flanks[tiger_id] = flank_list

        self._save_cache(detector_mode)

    def identify(
        self, crop_image: Image.Image, top_k: int = 3, flank: Optional[str] = None
    ) -> Dict:
        """Matches a tiger crop against the gallery embeddings.

        Returns match decision, best identity, confidence score, and candidate ranks.
        """
        query_emb = extract_features(crop_image)  # [768]
        q_orange_pct, q_white_pct = extract_coat_profile(crop_image)
        q_white = is_white_coat(q_orange_pct, q_white_pct)
        q_orange = is_orange_coat(q_orange_pct)
        q_flank = (flank or "any").lower()
        coat_label = (
            "White Tiger Coat"
            if q_white
            else "Orange / Bengal Coat"
            if q_orange
            else "Shaded / Neutral Coat"
        )

        scores_by_tiger: List[Dict] = []

        for tiger_id, emb_matrix in self.gallery_embeddings.items():
            sims = torch.mv(emb_matrix, query_emb).clone()  # [N_embs]

            # Penalize clear white-coat vs orange-coat mismatches only
            g_coats = self.gallery_coats.get(tiger_id, [])
            g_flanks = self.gallery_flanks.get(tiger_id, [])
            for idx, (go, gw) in enumerate(g_coats):
                if (q_white and is_orange_coat(go)) or (q_orange and is_white_coat(go, gw)):
                    sims[idx] = sims[idx] * 0.75
                if q_flank in ("left", "right") and idx < len(g_flanks):
                    gf = g_flanks[idx]
                    if gf in ("left", "right") and gf != q_flank:
                        sims[idx] = sims[idx] * 0.70

            best_sim, best_idx = torch.max(sims, dim=0)
            score = float(best_sim.item())

            ref_images = self.gallery_img_names.get(
                tiger_id, self.gallery_info[tiger_id]["gallery_images"]
            )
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
                "coat_color": coat_label,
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
            "coat_color": coat_label,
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
        coat = extract_coat_profile(crop_image)
        self.gallery_embeddings[tiger_id] = emb.unsqueeze(0)
        self.gallery_coats[tiger_id] = [coat]
        self.gallery_img_names[tiger_id] = [ref_filename]
        self.gallery_flanks[tiger_id] = ["any"]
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
        coat = extract_coat_profile(crop_image)
        if tiger_id in self.gallery_embeddings:
            self.gallery_embeddings[tiger_id] = torch.cat(
                [self.gallery_embeddings[tiger_id], emb.unsqueeze(0)], dim=0
            )
            self.gallery_coats.setdefault(tiger_id, []).append(coat)
            self.gallery_img_names.setdefault(tiger_id, []).append(ref_filename)
            self.gallery_flanks.setdefault(tiger_id, []).append("any")
        else:
            self.gallery_embeddings[tiger_id] = emb.unsqueeze(0)
            self.gallery_coats[tiger_id] = [coat]
            self.gallery_img_names[tiger_id] = [ref_filename]
            self.gallery_flanks[tiger_id] = ["any"]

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
