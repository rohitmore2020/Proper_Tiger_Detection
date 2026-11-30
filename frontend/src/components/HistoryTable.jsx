import { getUploadImageUrl } from "../services/api";

export default function HistoryTable({
  records,
  selectedId,
  onSelectRecord,
  onDeleteRecord,
  onRefresh,
}) {
  return (
    <section className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="12" cy="12" r="10" />
            <polyline points="12 6 12 12 16 14" />
          </svg>
          Detection &amp; Identification History
        </h2>
        <button type="button" className="btn-secondary" onClick={onRefresh}>
          Refresh
        </button>
      </div>

      {records.length === 0 ? (
        <div className="empty-state">No detection records logged in SQLite yet.</div>
      ) : (
        <div className="table-scroll">
          <table className="history-table">
            <thead>
              <tr>
                <th>Preview</th>
                <th>Filename</th>
                <th>Timestamp</th>
                <th>Predicted ID</th>
                <th>Similarity</th>
                <th>Det. Conf</th>
                <th>Latency</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {records.map((rec) => {
                const isKnown = Boolean(rec.is_known);
                const thumb = getUploadImageUrl(rec.image_url);
                return (
                  <tr
                    key={rec.id}
                    className={`history-row ${selectedId === rec.id ? "selected" : ""}`}
                    onClick={() => onSelectRecord(rec)}
                  >
                    <td>
                      {thumb ? (
                        <img
                          src={thumb}
                          alt={rec.filename}
                          className="history-thumb"
                        />
                      ) : (
                        "—"
                      )}
                    </td>
                    <td className="mono">{rec.filename}</td>
                    <td style={{ color: "var(--text-secondary)" }}>
                      {new Date(rec.timestamp).toLocaleString()}
                    </td>
                    <td>
                      <span className={`badge ${isKnown ? "known" : "unknown"}`}>
                        {isKnown ? rec.predicted_id : "Unknown"}
                      </span>
                    </td>
                    <td className="mono">
                      {(rec.similarity_score * 100).toFixed(1)}%
                    </td>
                    <td className="mono">
                      {((rec.detection_confidence || 0) * 100).toFixed(1)}%
                    </td>
                    <td className="mono" style={{ color: "var(--text-secondary)" }}>
                      {rec.processing_time_ms} ms
                    </td>
                    <td>
                      {onDeleteRecord && (
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={(e) => {
                            e.stopPropagation();
                            onDeleteRecord(rec.id);
                          }}
                        >
                          Delete
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

