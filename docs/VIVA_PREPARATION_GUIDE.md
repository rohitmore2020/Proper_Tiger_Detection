# Viva Defense Preparation Guide — Tiger Detection & Re-Identification

## 1. Core Architecture & Design Questions

### Q1: Why did you choose DINOv2 instead of traditional SIFT/SURF or a standard ImageNet ResNet?
- **SIFT/SURF:** Hand-crafted local keypoint descriptors are brittle under pose changes, partial occlusion, lighting shifts, and background clutter in wildlife camera-trap images.
- **Supervised ImageNet ResNet:** Supervised classification models learn features optimized to separate *species* (e.g., "tiger" vs. "lion"), discarding fine-grained *instance-level* stripe differences needed to tell Tiger A apart from Tiger B.
- **DINOv2 (`facebook/dinov2-small`):** Trained via self-supervised learning on 142M curated images, DINOv2 preserves rich spatial and fine-grained texture representations (such as unique coat stripe geometry) without requiring thousands of labeled tiger bounding boxes for fine-tuning.

### Q2: How are stripe patterns encoded without manual flank segmentation?
- DINOv2's Vision Transformer (ViT) splits the cropped tiger image into $14 \times 14$ pixel patches and applies multi-head self-attention across all patches.
- The resulting 384-dimensional `[CLS]` embedding aggregates global coat geometry and local stripe arrangement holistically.
- By first running YOLOv8n to crop tightly around the tiger (with 5% context padding), background foliage noise is suppressed before feature extraction.

### Q3: How does the system prevent false matches when an unknown tiger appears?
- We use a **dual-decision open-set rule** with cosine similarity threshold $\tau = 0.72$.
- After computing the maximum cosine similarity $s^*$ across all gallery embeddings, the system only assigns a known `TIGER_XX` identity if $s^* \ge 0.72$.
- If $s^* < 0.72$ (for example, probe `000029.jpg` scored `0.2633`), the system flags the result as `Unknown` (`is_known = false`) rather than forcing a false-positive match.

### Q4: Why use in-memory PyTorch cosine similarity instead of a vector database like Milvus or Pinecone?
- Our curated reference gallery contains 66 images across 6 tiger identities (`[N, 384]` tensors).
- Matrix-vector multiplication (`torch.mv`) over 66 vectors takes under 1 millisecond in memory, avoiding network overhead, external container dependencies, and unnecessary infrastructure complexity.

### Q5: How does the detector handle close-up tiger portraits where COCO YOLOv8n does not fire?
- Standard COCO-pretrained YOLOv8n does not have a dedicated "tiger" class (tigers typically trigger `cat` or `bear` classes).
- When a probe image is already a tight close-up crop of a tiger's face or flank (missing full-body silhouette), YOLO may return no detection (`detected = False`).
- Rather than failing, `detector.py` gracefully falls back to passing the full frame to DINOv2, allowing Re-ID to still succeed (e.g., `000089.jpg` and `000097.jpg` achieved `0.8590` and `0.8761` similarity via full-frame fallback).

---

## 2. Failure Analysis & Future Improvements
- **Observed Failures in Evaluation (3/11 known probes):**
  - `000100.jpg` (`TIGER_01`, `1.8 KB` very low-resolution thumbnail) scored `0.4736` and was rejected as `Unknown` due to severe pixelation losing stripe detail.
  - `000077.jpg` (`TIGER_06`) had only 1 gallery reference image (`000035.jpg`), making single-shot matching sensitive to viewpoint differences.
  - `000085.jpg` (`TIGER_01`) was confused with `TIGER_03` due to similar flank angle and no YOLO crop.
- **Future Enhancements:**
  1. Fine-tune a dedicated YOLOv8 wildlife detector on Amur/Bengal tiger bounding boxes.
  2. Add Left-Flank vs. Right-Flank viewpoint metadata tags so left-side probes only compare against left-side gallery images.
  3. Expand gallery size per individual (minimum 5–10 multi-angle images per tiger).

