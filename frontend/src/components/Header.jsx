export default function Header({ apiOnline, totalDetections, knownCount }) {
  return (
    <header className="header">
      <div className="brand">
        <div className="brand-icon" aria-hidden="true">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
            <path d="M4 7V4h3M20 7V4h-3M4 17v3h3M20 17v3h-3" />
            <circle cx="12" cy="12" r="4" />
          </svg>
        </div>
        <div>
          <h1 className="brand-title">PantheraID</h1>
          <p className="brand-subtitle">
            YOLOv8 + DINOv2 Individual Tiger Detection &amp; Re-Identification
          </p>
        </div>
      </div>

      <div className="header-stats">
        <div className="stat-pill">
          <span className={`status-dot ${apiOnline ? "online" : "offline"}`} />
          <span>API:</span>
          <strong>{apiOnline ? "Online" : "Offline"}</strong>
        </div>
        <div className="stat-pill">
          <span>Logged Scans:</span>
          <strong>{totalDetections}</strong>
        </div>
        <div className="stat-pill">
          <span>Known Matches:</span>
          <strong>{knownCount}</strong>
        </div>
      </div>
    </header>
  );
}

