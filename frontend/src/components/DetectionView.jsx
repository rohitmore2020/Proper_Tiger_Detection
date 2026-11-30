import { useCallback, useEffect, useRef } from "react";

export default function DetectionView({ imageSrc, analysis }) {
  const imgRef = useRef(null);
  const canvasRef = useRef(null);

  const drawOverlay = useCallback(() => {
    const img = imgRef.current;
    const canvas = canvasRef.current;
    if (!img || !canvas) return;

    const displayW = img.clientWidth;
    const displayH = img.clientHeight;
    if (!displayW || !displayH) return;

    canvas.width = displayW;
    canvas.height = displayH;

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, displayW, displayH);

    const det = analysis?.detection;
    if (!det?.detected || !det.box || det.box.length !== 4) return;

    const origW = analysis.width || img.naturalWidth || displayW;
    const origH = analysis.height || img.naturalHeight || displayH;
    const scaleX = displayW / origW;
    const scaleY = displayH / origH;

    const [x1, y1, x2, y2] = det.box;
    const rx = x1 * scaleX;
    const ry = y1 * scaleY;
    const rw = (x2 - x1) * scaleX;
    const rh = (y2 - y1) * scaleY;

    // Bounding box
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(rx, ry, rw, rh);

    // Subtle fill highlight
    ctx.fillStyle = "rgba(245, 158, 11, 0.08)";
    ctx.fillRect(rx, ry, rw, rh);

    // Label pill
    const confPct = `${(det.confidence * 100).toFixed(1)}%`;
    const label = `TIGER ${confPct}`;
    ctx.font = "600 12px 'JetBrains Mono', monospace";
    const textW = ctx.measureText(label).width;
    const padX = 8;
    const boxH = 22;
    const labelY = ry > boxH + 4 ? ry - boxH - 2 : ry + 4;

    ctx.fillStyle = "#f59e0b";
    ctx.fillRect(rx, labelY, textW + padX * 2, boxH);

    ctx.fillStyle = "#090d16";
    ctx.fillText(label, rx + padX, labelY + 15);
  }, [analysis]);

  useEffect(() => {
    drawOverlay();
    window.addEventListener("resize", drawOverlay);
    return () => window.removeEventListener("resize", drawOverlay);
  }, [drawOverlay, imageSrc]);

  const det = analysis?.detection;

  return (
    <section className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
            <circle cx="12" cy="12" r="3" />
          </svg>
          Detection Viewport
        </h2>
        {analysis && (
          <span className="meta-chip">{analysis.processing_time_ms} ms</span>
        )}
      </div>

      <div className="canvas-wrapper">
        {imageSrc ? (
          <div className="canvas-inner">
            <img
              ref={imgRef}
              src={imageSrc}
              alt="Tiger probe preview"
              className="detection-img"
              onLoad={drawOverlay}
            />
            <canvas ref={canvasRef} className="detection-canvas" />
          </div>
        ) : (
          <div className="empty-state">
            Upload an image or select a record from history to inspect detections.
          </div>
        )}
      </div>

      {analysis && (
        <div className="detection-meta-row">
          <span className="meta-chip">
            Status:{" "}
            {det?.detected
              ? "Tiger Detected"
              : analysis.identification?.matched_id === "No Tiger"
                ? "No Tiger Detected"
                : "Fallback Full-Frame"}
          </span>
          <span className="meta-chip">
            Det. Conf: {((det?.confidence || 0) * 100).toFixed(1)}%
          </span>
          {det?.box?.length === 4 && (
            <span className="meta-chip">
              Box: [{det.box.map((v) => Math.round(v)).join(", ")}]
            </span>
          )}
          <span className="meta-chip">
            Resolution: {analysis.width} × {analysis.height}
          </span>
        </div>
      )}
    </section>
  );
}

