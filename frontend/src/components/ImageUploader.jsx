import { useRef, useState } from "react";

const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_SIZE_BYTES = 10 * 1024 * 1024;

export default function ImageUploader({
  selectedFile,
  onFileSelect,
  onAnalyze,
  loading,
  onValidationError,
  flank,
  onFlankChange,
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const validateAndSelect = (file) => {
    if (!file) return;
    if (!ALLOWED_TYPES.includes(file.type)) {
      onValidationError("Unsupported format. Please upload a JPEG, PNG, or WebP image.");
      return;
    }
    if (file.size > MAX_SIZE_BYTES) {
      onValidationError("Image exceeds the 10 MB size limit.");
      return;
    }
    onValidationError(null);
    onFileSelect(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    validateAndSelect(file);
  };

  return (
    <section className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="17 8 12 3 7 8" />
            <line x1="12" y1="3" x2="12" y2="15" />
          </svg>
          Upload Tiger Probe Image
        </h2>
      </div>

      <div
        className={`dropzone ${dragging ? "dragging" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          hidden
          onChange={(e) => validateAndSelect(e.target.files?.[0])}
        />
        <div className="dropzone-icon">
          <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
            <circle cx="8.5" cy="8.5" r="1.5" />
            <polyline points="21 15 16 10 5 21" />
          </svg>
        </div>
        <p className="dropzone-title">
          Drag &amp; drop a tiger image here, or click to browse
        </p>
        <p className="dropzone-hint">Supports JPG, PNG, WebP up to 10 MB</p>
      </div>

      <div className="uploader-actions">
        <span className="file-meta">
          {selectedFile
            ? `${selectedFile.name} (${(selectedFile.size / 1024).toFixed(1)} KB)`
            : "No image selected"}
        </span>
        <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
          {onFlankChange && (
            <select
              aria-label="Flank viewpoint"
              value={flank}
              onChange={(e) => onFlankChange(e.target.value)}
              style={{
                padding: "8px 10px",
                borderRadius: "8px",
                border: "1px solid var(--border-subtle)",
                background: "var(--bg-primary)",
                color: "var(--text-primary)",
                fontSize: "0.82rem",
              }}
            >
              <option value="any">Flank: Any</option>
              <option value="left">Left Flank</option>
              <option value="right">Right Flank</option>
            </select>
          )}
          <button
            type="button"
            className="btn-primary"
            disabled={!selectedFile || loading}
            onClick={onAnalyze}
          >
            {loading ? (
              <>
                <span className="spinner" />
                Analyzing...
              </>
            ) : (
              "Detect & Identify"
            )}
          </button>
        </div>
      </div>
    </section>
  );
}

