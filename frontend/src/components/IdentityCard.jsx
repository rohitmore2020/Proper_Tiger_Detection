import { useState } from "react";
import { getReferenceImageUrl } from "../services/api";

const THRESHOLD = 0.72;

export default function IdentityCard({
  analysis,
  queryImageSrc,
  onEnroll,
  enrolling,
}) {
  const [customName, setCustomName] = useState("");
  const idRes = analysis?.identification;

  if (!idRes) {
    return (
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
              <circle cx="12" cy="7" r="4" />
            </svg>
            Re-Identification Result
          </h2>
        </div>
        <div className="empty-state">
          Run detection on a probe image to view DINOv2 identity matching and similarity scores.
        </div>
      </section>
    );
  }

  const scorePct = Math.min(100, Math.max(0, idRes.similarity_score * 100));
  const refUrl = getReferenceImageUrl(idRes.reference_image);
  const isNoTiger = idRes.matched_id === "No Tiger";

  return (
    <section className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
            <circle cx="12" cy="7" r="4" />
          </svg>
          Re-Identification Result
        </h2>
        <div style={{ display: "flex", gap: "8px", alignItems: "center", flexWrap: "wrap" }}>
          {idRes.coat_color && !isNoTiger && (
            <span className="meta-chip">{idRes.coat_color}</span>
          )}
          <span className={`badge ${idRes.is_known ? "known" : "unknown"}`}>
            {idRes.is_known ? "Known Individual" : isNoTiger ? "Not a Tiger" : "Unknown Tiger"}
          </span>
        </div>
      </div>

      <div className={`identity-hero ${idRes.is_known ? "known" : "unknown"}`}>
        <div>
          <h3 className="identity-id">
            {idRes.is_known ? idRes.matched_id : isNoTiger ? "NO TIGER DETECTED" : "UNKNOWN TIGER"}
          </h3>
          <p className="identity-name">
            {idRes.is_known
              ? idRes.name
              : isNoTiger
                ? "Image does not match tiger coat features (< 55%)"
                : `Below gallery threshold (τ = ${THRESHOLD.toFixed(2)})`}
          </p>
        </div>
        <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700 }}>
          {scorePct.toFixed(1)}%
        </div>
      </div>

      <div className="gauge-block">
        <div className="gauge-labels">
          <span>Cosine Similarity Score</span>
          <strong>{idRes.similarity_score.toFixed(4)}</strong>
        </div>
        <div className="gauge-track">
          <div
            className={`gauge-fill ${idRes.is_known ? "known" : "unknown"}`}
            style={{ width: `${scorePct}%` }}
          />
          <div
            className="gauge-threshold"
            style={{ left: `${THRESHOLD * 100}%` }}
            title={`Threshold τ = ${THRESHOLD}`}
          />
        </div>
        <div className="gauge-threshold-label">
          Decision Threshold: τ = {THRESHOLD.toFixed(2)} (72.0%)
        </div>
      </div>

      {(queryImageSrc || refUrl) && (
        <div className="ref-comparison">
          {queryImageSrc && (
            <div className="ref-box">
              <img src={queryImageSrc} alt="Query tiger" />
              <span>Probe Query</span>
            </div>
          )}
          {refUrl && (
            <div className="ref-box">
              <img src={refUrl} alt={`Reference ${idRes.matched_id}`} />
              <span>
                Closest Gallery Match ({idRes.reference_image})
              </span>
            </div>
          )}
        </div>
      )}

      {!idRes.is_known && !isNoTiger && onEnroll && (
        <div
          style={{
            marginBottom: "18px",
            padding: "12px",
            borderRadius: "10px",
            background: "var(--amber-dim)",
            border: "1px solid var(--border-accent)",
            display: "flex",
            flexDirection: "column",
            gap: "10px",
          }}
        >
          <div style={{ fontSize: "0.82rem", fontWeight: 600, color: "var(--amber)" }}>
            Novel Tiger Detected — Register in Gallery?
          </div>
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
            <input
              type="text"
              placeholder="Optional name (e.g. Bengal Tiger #08)"
              value={customName}
              onChange={(e) => setCustomName(e.target.value)}
              style={{
                flex: 1,
                minWidth: "160px",
                padding: "8px 10px",
                borderRadius: "8px",
                border: "1px solid var(--border-subtle)",
                background: "var(--bg-primary)",
                color: "var(--text-primary)",
                fontSize: "0.82rem",
              }}
            />
            <button
              type="button"
              className="btn-primary"
              disabled={enrolling}
              onClick={() => {
                onEnroll(customName);
                setCustomName("");
              }}
            >
              {enrolling ? "Enrolling..." : "Enroll as New Tiger"}
            </button>
          </div>
        </div>
      )}

      {idRes.top_candidates?.length > 0 && (
        <div>
          <div
            style={{
              fontSize: "0.78rem",
              fontWeight: 600,
              color: "var(--text-secondary)",
              textTransform: "uppercase",
              letterSpacing: "0.05em",
              marginBottom: "8px",
            }}
          >
            Top Gallery Candidates
          </div>
          <div className="candidates-list">
            {idRes.top_candidates.map((c) => (
              <div key={c.tiger_id} className="candidate-row">
                <div className="candidate-left">
                  {c.reference_image && (
                    <img
                      src={getReferenceImageUrl(c.reference_image)}
                      alt={c.tiger_id}
                      className="candidate-thumb"
                    />
                  )}
                  <div>
                    <div className="mono" style={{ fontSize: "0.85rem", fontWeight: 600 }}>
                      {c.tiger_id}
                    </div>
                    <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                      {c.name}
                    </div>
                  </div>
                </div>
                <span className="candidate-score">
                  {(c.similarity_score * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}

