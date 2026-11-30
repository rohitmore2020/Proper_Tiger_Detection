import { useRef, useState } from "react";
import { getReferenceImageUrl } from "../services/api";

export default function GalleryView({ gallery, history, onAddPhoto, addingPhoto }) {
  const [expandedId, setExpandedId] = useState(null);
  const fileInputRef = useRef(null);
  const tigers = gallery?.tigers || [];

  const sightingsById = history.reduce((acc, rec) => {
    if (rec.is_known && rec.predicted_id) {
      acc[rec.predicted_id] = (acc[rec.predicted_id] || 0) + 1;
    }
    return acc;
  }, {});

  if (tigers.length === 0) {
    return (
      <section className="card">
        <div className="empty-state">
          No cataloged tigers loaded. Ensure the backend API is online.
        </div>
      </section>
    );
  }

  const expandedTiger = tigers.find((t) => t.tiger_id === expandedId);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "24px" }}>
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <rect x="3" y="3" width="7" height="7" />
              <rect x="14" y="3" width="7" height="7" />
              <rect x="14" y="14" width="7" height="7" />
              <rect x="3" y="14" width="7" height="7" />
            </svg>
            Cataloged Tigers Dashboard ({gallery.total_tigers} Individuals · {gallery.total_reference_images} Reference Images)
          </h2>
        </div>

        <div className="gallery-grid">
          {tigers.map((tiger) => {
            const isSelected = expandedId === tiger.tiger_id;
            const sightings = sightingsById[tiger.tiger_id] || 0;
            return (
              <div
                key={tiger.tiger_id}
                className={`tiger-card ${isSelected ? "selected" : ""}`}
                onClick={() =>
                  setExpandedId(isSelected ? null : tiger.tiger_id)
                }
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    setExpandedId(isSelected ? null : tiger.tiger_id);
                  }
                }}
              >
                <img
                  src={getReferenceImageUrl(tiger.sample_reference)}
                  alt={tiger.name}
                  className="tiger-card-img"
                />
                <div className="tiger-card-body">
                  <div className="tiger-card-top">
                    <span className="mono" style={{ fontWeight: 700, color: "var(--amber)" }}>
                      {tiger.tiger_id}
                    </span>
                    <span className="meta-chip">{tiger.image_count} refs</span>
                  </div>
                  <div style={{ fontSize: "0.88rem", fontWeight: 500 }}>
                    {tiger.name}
                  </div>
                  <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: "4px" }}>
                    Logged Sightings: <strong className="mono">{sightings}</strong>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {expandedTiger && (
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              {expandedTiger.tiger_id} — {expandedTiger.name} Reference Gallery ({expandedTiger.image_count} photos)
            </h2>
            <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
              {onAddPhoto && (
                <>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    hidden
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) onAddPhoto(expandedTiger.tiger_id, f);
                      e.target.value = "";
                    }}
                  />
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={addingPhoto}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    {addingPhoto ? "Uploading..." : "+ Add Reference Photo"}
                  </button>
                </>
              )}
              <button
                type="button"
                className="btn-secondary"
                onClick={() => setExpandedId(null)}
              >
                Close
              </button>
            </div>
          </div>
          <div className="ref-strip">
            {expandedTiger.gallery_images.map((imgName) => (
              <div key={imgName} className="ref-strip-item">
                <img
                  src={getReferenceImageUrl(imgName)}
                  alt={`${expandedTiger.tiger_id} ${imgName}`}
                />
                <span className="mono">{imgName}</span>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

