# PantheraID — Automated Tiger Detection & Individual Re-Identification

An end-to-end computer vision and web application for detecting tigers in wildlife photographs, identifying individual tigers from their unique coat stripe patterns, distinguishing white vs. orange Bengal coats, and logging sightings in SQLite.

**Author:** Rohit Parmeshwar More (`2023BIT056`)  
**Programme:** Final Year B.Tech. in Information Technology — SGGSIE&T, Nanded  
**Project Guide:** Dr. G. K. Pakle

---

## Key Features

* **Tiger-Specific Detection (`YOLOv8`):** Uses ATRW tiger-trained YOLOv8 weights (`best_yolov8.pt`, with `yolov8n.pt` fallback) to localize tigers (`91.7%` detection rate on the test split) with 5% context padding and automatic full-frame fallback on close-ups.
* **Individual Re-Identification (`DINOv2-small`):** Extracts 384-dimensional L2-normalized embeddings from `facebook/dinov2-small` and matches against the curated reference gallery using cosine similarity.
* **Coat Color & Non-Tiger Filtering:**
  * **Species Gate (`< 0.55`):** Rejects non-tiger animals/objects (e.g., dogs, people, vehicles) as `No Tiger Detected`.
  * **Center-Crop Coat Color Detector:** Distinguishes `White Tiger Coat` from `Orange / Bengal Coat` and `Shaded / Neutral Coat` to prevent cross-coat confusion.
  * **Open-Set Unknown Rejection (`< 0.72`):** Flags novel tigers as `Unknown Tiger` instead of forcing false matches.
* **Interactive React Dashboard:**
  * **Scanner & Detection:** Drag-and-drop upload, HTML5 `<canvas>` bounding-box overlay, similarity gauge, coat-color badge, side-by-side reference comparison, and Top-3 candidates.
  * **One-Click New Tiger Enrollment:** Register novel `Unknown Tiger` detections into the gallery (`TIGER_XX`) immediately without restarting the server.
  * **Tigers Dashboard:** Browse all cataloged individuals, view logged sightings, and upload additional reference photos to any existing tiger.
* **SQLite Persistence & Disk Cache:** Logs every scan in `backend/tiger_detection.db` via `aiosqlite` (with delete support) and caches gallery embeddings to `dataset/gallery_cache.pt` for fast startup.

---

## System Architecture

```mermaid
flowchart LR
    U[React + Vite UI] -->|POST /api/v1/detect-and-identify| API[FastAPI Backend]
    API -->|1. Detect & Crop| YOLO[YOLOv8 Tiger Detector]
    YOLO -->|2. 384-d Embedding + Coat Check| DINO[DINOv2-small Re-ID Engine]
    DINO -->|"< 0.55"| NT[No Tiger Detected]
    DINO -->|"0.55 - 0.72"| UNK[Unknown Tiger + Enroll]
    DINO -->|">= 0.72"| MATCH[Matched TIGER_XX]
    API -->|Persist| DB[(SQLite: tiger_detection.db)]
```

---

## Project Structure

```text
Proper_Tiger_Detection/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI REST endpoints & static mounts
│   │   ├── db.py                    # Async SQLite persistence (aiosqlite)
│   │   └── services/
│   │       ├── detector.py          # YOLOv8 tiger detector + padding
│   │       ├── feature_extractor.py # DINOv2-small embedding extractor
│   │       └── reid_engine.py       # Gallery cache, coat check, cosine matching
│   ├── tests/                       # Pytest suite & 12-probe benchmark
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── App.jsx
│       ├── services/api.js
│       └── components/              # Header, ImageUploader, DetectionView,
│                                    # IdentityCard, HistoryTable, GalleryView
├── dataset/
│   ├── metadata.json                # Cataloged tiger identities & test probes
│   ├── reference/                   # Reference gallery images
│   └── test/                        # Evaluation probe images
├── docs/
│   ├── Tiger_Detection_Project_Report.pdf
│   ├── SYSTEM_ARCHITECTURE.md
│   ├── VIVA_PREPARATION_GUIDE.md
│   └── SDLC_PHASE_TRACKER.md
└── Dockerfile                       # Container setup for Hugging Face Spaces
```

---

## Quick Start (Local Development)

### 1. Backend (FastAPI)
```bash
PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```
*(Optional: Place `best_yolov8.pt` in the repository root for tiger-only detection; otherwise `yolov8n.pt` is used as fallback.)*

### 2. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev -- --port 5173
```
Open `http://localhost:5173` in your browser.

### 3. Tests & Benchmark
```bash
PYTHONPATH=backend backend/.venv/bin/pytest backend/tests/test_api.py backend/tests/test_detector.py backend/tests/test_history.py backend/tests/test_reid.py
PYTHONPATH=backend backend/.venv/bin/python backend/tests/evaluate_pipeline.py
```

---

## Documentation

* [Final Project Report (PDF)](docs/Tiger_Detection_Project_Report.pdf)
* [System Architecture & Math](docs/SYSTEM_ARCHITECTURE.md)
* [Viva Preparation Guide](docs/VIVA_PREPARATION_GUIDE.md)
* [SDLC Phase Tracker](docs/SDLC_PHASE_TRACKER.md)

