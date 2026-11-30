const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export function getUploadImageUrl(imageUrl) {
  if (!imageUrl) return null;
  if (imageUrl.startsWith("http")) return imageUrl;
  return `${API_BASE_URL}${imageUrl}`;
}

export function getReferenceImageUrl(referenceImage) {
  if (!referenceImage) return null;
  if (referenceImage.startsWith("http")) return referenceImage;
  return `${API_BASE_URL}/static/reference/${referenceImage}`;
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  if (!response.ok) {
    throw new Error("Backend API is unreachable");
  }
  return response.json();
}

export async function detectAndIdentify(file, flank = "any") {
  const formData = new FormData();
  formData.append("file", file);

  const query = flank && flank !== "any" ? `?flank=${encodeURIComponent(flank)}` : "";
  const response = await fetch(`${API_BASE_URL}/api/v1/detect-and-identify${query}`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const err = await response.json();
      if (err.detail) detail = err.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }

  return response.json();
}

export async function fetchHistory(limit = 50, offset = 0) {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/history?limit=${limit}&offset=${offset}`
  );
  if (!response.ok) {
    throw new Error("Failed to load detection history");
  }
  return response.json();
}

export async function deleteHistoryRecord(recordId) {
  const response = await fetch(`${API_BASE_URL}/api/v1/history/${recordId}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error("Failed to delete history record");
  }
  return response.json();
}

export async function fetchGallery() {
  const response = await fetch(`${API_BASE_URL}/api/v1/gallery`);
  if (!response.ok) {
    throw new Error("Failed to load tiger gallery");
  }
  return response.json();
}

export async function enrollNewTiger({ filename, name, box, record_id }) {
  const response = await fetch(`${API_BASE_URL}/api/v1/gallery/enroll`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename, name, box, record_id }),
  });
  if (!response.ok) {
    let detail = `Enrollment failed (${response.status})`;
    try {
      const err = await response.json();
      if (err.detail) detail = err.detail;
    } catch {
      // ignore non-JSON error
    }
    throw new Error(detail);
  }
  return response.json();
}

export async function addImageToTiger(tigerId, file) {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(`${API_BASE_URL}/api/v1/gallery/${tigerId}/add-image`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    let detail = `Failed to add image (${response.status})`;
    try {
      const err = await response.json();
      if (err.detail) detail = err.detail;
    } catch {
      // ignore non-JSON error
    }
    throw new Error(detail);
  }
  return response.json();
}
