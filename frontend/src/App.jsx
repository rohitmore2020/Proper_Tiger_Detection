import { useCallback, useEffect, useState } from "react";
import Header from "./components/Header";
import ImageUploader from "./components/ImageUploader";
import DetectionView from "./components/DetectionView";
import IdentityCard from "./components/IdentityCard";
import HistoryTable from "./components/HistoryTable";
import GalleryView from "./components/GalleryView";
import {
  addImageToTiger,
  checkHealth,
  deleteHistoryRecord,
  detectAndIdentify,
  enrollNewTiger,
  fetchGallery,
  fetchHistory,
  getUploadImageUrl,
} from "./services/api";

export default function App() {
  const [activeTab, setActiveTab] = useState("scanner");
  const [apiOnline, setApiOnline] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [flank, setFlank] = useState("any");
  const [previewUrl, setPreviewUrl] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [history, setHistory] = useState([]);
  const [gallery, setGallery] = useState({ total_tigers: 0, total_reference_images: 0, tigers: [] });
  const [loading, setLoading] = useState(false);
  const [enrolling, setEnrolling] = useState(false);
  const [addingPhoto, setAddingPhoto] = useState(false);
  const [error, setError] = useState(null);

  const loadHistory = useCallback(async () => {
    try {
      const data = await fetchHistory(50, 0);
      setHistory(data.records || []);
    } catch {
      // History failure handled via health/error state if backend is offline
    }
  }, []);

  const loadGallery = useCallback(async () => {
    try {
      const g = await fetchGallery();
      setGallery(g);
    } catch {
      // Gallery failure handled via health/error state if backend is offline
    }
  }, []);

  useEffect(() => {
    let mounted = true;
    async function init() {
      try {
        await checkHealth();
        if (mounted) {
          setApiOnline(true);
          loadHistory();
          loadGallery();
        }
      } catch {
        if (mounted) setApiOnline(false);
      }
    }
    init();
    return () => {
      mounted = false;
    };
  }, [loadHistory, loadGallery]);

  const handleFileSelect = (file) => {
    setSelectedFile(file);
    setAnalysis(null);
    if (previewUrl && previewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(previewUrl);
    }
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const result = await detectAndIdentify(selectedFile, flank);
      setAnalysis(result);
      setApiOnline(true);
      await loadHistory();
    } catch (err) {
      setError(err.message || "Failed to process image.");
    } finally {
      setLoading(false);
    }
  };

  const handleSelectHistory = (rec) => {
    setError(null);
    setSelectedFile(null);
    setPreviewUrl(getUploadImageUrl(rec.image_url));
    setAnalysis({
      id: rec.id,
      filename: rec.filename,
      image_url: rec.image_url,
      width: rec.width,
      height: rec.height,
      detection: {
        detected: Boolean(rec.detected),
        box: [rec.bbox_x1, rec.bbox_y1, rec.bbox_x2, rec.bbox_y2],
        confidence: rec.detection_confidence,
      },
      identification: {
        matched_id: rec.predicted_id,
        name: rec.tiger_name,
        similarity_score: rec.similarity_score,
        is_known: Boolean(rec.is_known),
        reference_image: rec.reference_image,
        top_candidates: [],
      },
      processing_time_ms: rec.processing_time_ms,
    });
  };

  const handleEnroll = async (customName) => {
    if (!analysis?.image_url) return;
    const savedFilename = analysis.image_url.split("/").pop();
    setEnrolling(true);
    setError(null);
    try {
      const enrolled = await enrollNewTiger({
        filename: savedFilename,
        name: customName,
        box: analysis.detection?.detected ? analysis.detection.box : null,
        record_id: analysis.id ?? null,
      });
      await Promise.all([loadGallery(), loadHistory()]);
      setAnalysis((prev) =>
        prev
          ? {
              ...prev,
              identification: {
                ...prev.identification,
                matched_id: enrolled.tiger_id,
                name: enrolled.name,
                is_known: true,
                similarity_score: 1.0,
                reference_image: enrolled.reference_image,
              },
            }
          : prev
      );
    } catch (err) {
      setError(err.message || "Failed to enroll new tiger.");
    } finally {
      setEnrolling(false);
    }
  };

  const handleAddPhotoToTiger = async (tigerId, file) => {
    setAddingPhoto(true);
    setError(null);
    try {
      await addImageToTiger(tigerId, file);
      await loadGallery();
    } catch (err) {
      setError(err.message || "Failed to add reference photo.");
    } finally {
      setAddingPhoto(false);
    }
  };

  const handleDeleteHistory = async (recordId) => {
    setError(null);
    try {
      await deleteHistoryRecord(recordId);
      if (analysis?.id === recordId) {
        setAnalysis(null);
        setPreviewUrl(null);
      }
      await loadHistory();
    } catch (err) {
      setError(err.message || "Failed to delete history record.");
    }
  };

  const knownCount = history.filter((r) => Boolean(r.is_known)).length;
  const activeImageSrc =
    previewUrl || (analysis?.image_url ? getUploadImageUrl(analysis.image_url) : null);

  return (
    <div className="app-shell">
      <Header
        apiOnline={apiOnline}
        totalDetections={history.length}
        knownCount={knownCount}
      />

      <nav className="tab-bar" aria-label="Dashboard sections">
        <button
          type="button"
          className={`tab-btn ${activeTab === "scanner" ? "active" : ""}`}
          onClick={() => setActiveTab("scanner")}
        >
          Scanner &amp; Detection
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "gallery" ? "active" : ""}`}
          onClick={() => {
            setActiveTab("gallery");
            loadGallery();
            loadHistory();
          }}
        >
          Tigers Dashboard ({gallery.total_tigers})
        </button>
      </nav>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setError(null)}
          >
            Dismiss
          </button>
        </div>
      )}

      {activeTab === "gallery" ? (
        <GalleryView
          gallery={gallery}
          history={history}
          onAddPhoto={handleAddPhotoToTiger}
          addingPhoto={addingPhoto}
        />
      ) : (
        <>
          <div className="main-grid">
            <div style={{ display: "flex", flexDirection: "column", gap: "24px" }}>
              <ImageUploader
                selectedFile={selectedFile}
                onFileSelect={handleFileSelect}
                onAnalyze={handleAnalyze}
                loading={loading}
                onValidationError={setError}
                flank={flank}
                onFlankChange={setFlank}
              />
              <DetectionView imageSrc={activeImageSrc} analysis={analysis} />
            </div>

            <IdentityCard
              analysis={analysis}
              queryImageSrc={activeImageSrc}
              onEnroll={handleEnroll}
              enrolling={enrolling}
            />
          </div>

          <HistoryTable
            records={history}
            selectedId={analysis?.id}
            onSelectRecord={handleSelectHistory}
            onDeleteRecord={handleDeleteHistory}
            onRefresh={loadHistory}
          />
        </>
      )}
    </div>
  );
}
