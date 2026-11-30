# Tiger Detection and Re-Identification System — Architecture & Technical Report

**Project:** Individual Tiger Detection & Re-Identification System (B.Tech Final-Year Project)  
**Stack:** React 19 (Vite), FastAPI, PyTorch (Apple Silicon MPS), Ultralytics YOLOv8n, Meta DINOv2 (`facebook/dinov2-small`), SQLite (`aiosqlite`)

---

## 1. System Architecture

The system follows a four-tier modular architecture designed for low-latency local inference on Apple Silicon:

```mermaid
flowchart LR
    U[User / Browser] -->|Upload Image| FE[React + Vite Dashboard]
    FE -->|POST /api/v1/detect-and-identify| API[FastAPI REST Server]
    API -->|1. Detect & Crop| DET[YOLOv8n Detector]
    DET -->|Tiger Crop| REID[DINOv2-Small Re-ID Engine]
    REID -->|Cosine Similarity vs Gallery| MATCH{Score >= 0.72?}
    MATCH -->|Yes| KNOWN[Predicted Tiger ID + Top-3]
    MATCH -->|No| UNK[Unknown Tiger]
    API -->|Persist Record| DB[(SQLite: tiger_detection.db)]
    API -->|JSON Response| FE
    FE -->|Render BBox & Gauge| U
```

### Tier Breakdown
1. **Client Tier (`frontend/`):** React SPA built with Vite. Provides drag-and-drop image upload, HTML5 `<canvas>` bounding-box overlay with responsive coordinate scaling, cosine similarity gauge, side-by-side reference gallery comparison, and an interactive SQLite history viewer.
2. **API Tier (`backend/app/main.py`):** Asynchronous FastAPI server handling multipart image validation (JPG/PNG/WebP $\le$ 10 MB), static file serving (`/static/uploads`, `/static/reference`), CORS, and REST endpoints (`/health`, `/api/v1/detect-and-identify`, `/api/v1/history`, `/api/v1/history/{id}`).
3. **Model Tier (`backend/app/services/`):**
   - **Detector (`detector.py`):** Pretrained YOLOv8n mapping animal classes with 5% context padding and automatic full-frame fallback when tight close-up crops lack full-body context.
   - **Re-ID Engine (`reid_engine.py` + `feature_extractor.py`):** Extracts L2-normalized 384-dimensional CLS embeddings from `facebook/dinov2-small` and compares against the pre-indexed reference gallery (`dataset/metadata.json`).
4. **Data Tier (`backend/app/db.py`):** Local SQLite database storing detection metadata, bounding box coordinates, matched identity, similarity score, reference image path, and end-to-end processing latency.

---

## 2. Mathematical Formulation

### 2.1 Feature Extraction & Normalization
Given a cropped tiger image $I_{\text{crop}}$, the DINOv2-small Vision Transformer outputs a 384-dimensional `[CLS]` token embedding $v \in \mathbb{R}^{384}$. Each embedding is L2-normalized to lie on the unit hypersphere:

$$\hat{v} = \frac{v}{\|v\|_2}$$

### 2.2 Cosine Similarity Matching
For each known individual $T_k$ in the gallery with $N_k$ reference embeddings $\{\hat{g}_{k,1}, \dots, \hat{g}_{k,N_k}\}$, the similarity between query $\hat{q}$ and tiger $T_k$ is the maximum pairwise cosine similarity (computed as a dot product of unit vectors):

$$S(q, T_k) = \max_{j \in \{1, \dots, N_k\}} \left( \hat{q}^\top \hat{g}_{k,j} \right)$$

### 2.3 Dual-Decision Threshold Rule
Let $k^* = \arg\max_k S(q, T_k)$ and $s^* = S(q, T_{k^*})$. With decision threshold $\tau = 0.72$:

$$\text{Identity}(q) = \begin{cases} T_{k^*} & \text{if } s^* \ge \tau \\ \text{Unknown} & \text{if } s^* < \tau \end{cases}$$

---

## 3. Database Schema (`detections`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `INTEGER PRIMARY KEY` | Auto-incremented record ID |
| `timestamp` | `TEXT` | ISO-8601 timestamp |
| `filename` | `TEXT` | Original uploaded filename |
| `image_url` | `TEXT` | Static URL path (`/static/uploads/...`) |
| `width`, `height` | `INTEGER` | Original image dimensions |
| `detected` | `INTEGER` | `1` if YOLO detected a bounding box, `0` if full-frame fallback |
| `bbox_x1..y2` | `REAL` | Bounding box pixel coordinates |
| `detection_confidence` | `REAL` | YOLO confidence score |
| `predicted_id` | `TEXT` | Matched Tiger ID or `Unknown` |
| `tiger_name` | `TEXT` | Human-readable label |
| `similarity_score` | `REAL` | Best cosine similarity score |
| `is_known` | `INTEGER` | `1` if $s^* \ge 0.72$, else `0` |
| `reference_image` | `TEXT` | Closest gallery reference filename |
| `processing_time_ms` | `REAL` | End-to-end request latency in milliseconds |

---

## 4. Quantitative Evaluation Results

Evaluated via `backend/tests/evaluate_pipeline.py` on the 12-probe test split (`dataset/test/`):

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Total Test Probes** | 12 | 11 known gallery identities + 1 novel unknown control |
| **YOLO Detection Rate** | 6 / 12 (50.0%) | Tightly cropped probes safely trigger full-frame fallback |
| **Known Top-1 Accuracy** | 8 / 11 (72.7%) | Correct individual match among gallery tigers |
| **Unknown Rejection Rate** | 1 / 1 (100.0%) | Novel probe (`000029.jpg`) rejected at score `0.2633 < 0.72` |
| **Mean Inference Latency** | **69.4 ms** | Min: `56.1 ms`, Max: `82.9 ms` (well below 1,500 ms target) |

---

## 5. Setup & Execution Guide

### Backend (FastAPI)
```bash
PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in a browser.

### Automated Tests & Benchmark
```bash
PYTHONPATH=backend backend/.venv/bin/pytest backend/tests/
PYTHONPATH=backend backend/.venv/bin/python backend/tests/evaluate_pipeline.py
```

