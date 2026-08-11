const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

export async function analyzeMeeting({ audioFile, videoFile, baselineMessages, suspectMessages, financialContext }) {
  const formData = new FormData();
  if (audioFile) formData.append("audio_file", audioFile);
  if (videoFile) formData.append("video_file", videoFile);

  if (baselineMessages.length > 0 && suspectMessages.length > 0) {
    formData.append(
      "text_payload",
      JSON.stringify({ baseline_messages: baselineMessages, suspect_messages: suspectMessages })
    );
  }

  if (financialContext) {
    formData.append("financial_context", JSON.stringify(financialContext));
  }

  const resp = await fetch(`${API_BASE}/api/analyze/meeting`, {
    method: "POST",
    body: formData,
  });

  if (!resp.ok) {
    const body = await resp.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed with status ${resp.status}`);
  }

  return resp.json();
}
