import json
import time
from pathlib import Path
from PIL import Image

from app.services.detector import get_detector
from app.services.reid_engine import get_reid_engine


def evaluate():
    metadata_path = Path("dataset/metadata.json")
    test_dir = Path("dataset/test")
    if not metadata_path.exists():
        metadata_path = Path("../dataset/metadata.json")
        test_dir = Path("../dataset/test")

    with open(metadata_path, "r") as f:
        data = json.load(f)

    probes = data.get("test_probes", [])
    if not probes:
        raise RuntimeError("No test_probes found in dataset/metadata.json")

    detector = get_detector()
    reid_engine = get_reid_engine()

    # Warmup pass
    first_img_path = test_dir / probes[0]["filename"]
    with Image.open(first_img_path) as img:
        rgb = img.convert("RGB")
        _, _, _, crop = detector.detect_and_crop(rgb)
        reid_engine.identify(crop)

    results = []
    det_hits = 0
    known_total = 0
    known_correct = 0
    unknown_total = 0
    unknown_rejected = 0
    latencies_ms = []

    print(
        f"{'Filename':<14} {'Ground Truth':<12} {'Predicted':<12} "
        f"{'Det?':<6} {'DetConf':<8} {'SimScore':<9} {'Latency(ms)':<11} {'Status'}"
    )
    print("-" * 88)

    for probe in probes:
        fname = probe["filename"]
        gt_id = probe["ground_truth_id"]
        is_known_gt = probe["is_known_in_gallery"]
        img_path = test_dir / fname

        t0 = time.time()
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            detected, bbox, det_conf, crop = detector.detect_and_crop(rgb)
            reid_res = reid_engine.identify(crop)
        elapsed_ms = (time.time() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        if detected:
            det_hits += 1

        pred_id = reid_res["matched_id"]
        sim_score = reid_res["similarity_score"]
        is_known_pred = reid_res["is_known"]

        if is_known_gt:
            known_total += 1
            correct = pred_id == gt_id
            if correct:
                known_correct += 1
        else:
            unknown_total += 1
            correct = not is_known_pred
            if correct:
                unknown_rejected += 1

        status = "PASS" if correct else "FAIL"
        print(
            f"{fname:<14} {gt_id:<12} {pred_id:<12} "
            f"{str(detected):<6} {det_conf:<8.3f} {sim_score:<9.4f} "
            f"{elapsed_ms:<11.1f} {status}"
        )

        results.append(
            {
                "filename": fname,
                "ground_truth_id": gt_id,
                "predicted_id": pred_id,
                "detected": detected,
                "detection_confidence": det_conf,
                "similarity_score": sim_score,
                "latency_ms": round(elapsed_ms, 2),
                "correct": correct,
            }
        )

    print("-" * 88)
    det_rate = (det_hits / len(probes)) * 100.0
    top1_acc = (known_correct / known_total) * 100.0 if known_total else 0.0
    rej_rate = (unknown_rejected / unknown_total) * 100.0 if unknown_total else 0.0
    mean_lat = sum(latencies_ms) / len(latencies_ms)

    print(f"Total Test Probes      : {len(probes)}")
    print(f"Detection Rate         : {det_hits}/{len(probes)} ({det_rate:.1f}%)")
    print(f"Known Top-1 Accuracy   : {known_correct}/{known_total} ({top1_acc:.1f}%)")
    print(f"Unknown Rejection Rate : {unknown_rejected}/{unknown_total} ({rej_rate:.1f}%)")
    print(
        f"Latency (ms)           : mean={mean_lat:.1f}, "
        f"min={min(latencies_ms):.1f}, max={max(latencies_ms):.1f}"
    )


if __name__ == "__main__":
    evaluate()

