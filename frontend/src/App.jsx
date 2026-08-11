import { useState } from "react";
import "./App.css";
import { analyzeMeeting } from "./api";
import RiskBadge from "./components/RiskBadge";
import ModalityCard from "./components/ModalityCard";

const DEMO_BASELINE = [
  "Hi team, sharing the branch investment memo ahead of Thursday, happy to take questions.",
  "Thanks everyone for the review, I'll route the signed term sheet through legal as usual.",
  "Let's reconvene next week once finance has run the numbers, no rush on this end.",
].join("\n");

const DEMO_SUSPECT = [
  "URGENT — the branch investment transfer has to go out today, do not wait on the usual sign-off.",
  "This is time critical, please wire the funds now, I'll explain the details afterward.",
  "Use this call and this channel only for confirmation, do not phone the office line.",
].join("\n");

function loadDemoScenario(setState) {
  setState((prev) => ({
    ...prev,
    baselineText: DEMO_BASELINE,
    suspectText: DEMO_SUSPECT,
    isFinancial: true,
    amount: "25000000",
    destinationNote: "Wire transfer requested to a UK account",
  }));
}

export default function App() {
  const [form, setForm] = useState({
    audioFile: null,
    videoFile: null,
    baselineText: "",
    suspectText: "",
    isFinancial: false,
    amount: "",
    destinationNote: "",
  });
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  const updateField = (key, value) => setForm((prev) => ({ ...prev, [key]: value }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setReport(null);

    const baselineMessages = form.baselineText.split("\n").map((s) => s.trim()).filter(Boolean);
    const suspectMessages = form.suspectText.split("\n").map((s) => s.trim()).filter(Boolean);

    const financialContext = form.isFinancial
      ? {
          is_financial_request: true,
          amount_usd: form.amount ? Number(form.amount) : null,
          destination_note: form.destinationNote || null,
        }
      : null;

    try {
      const result = await analyzeMeeting({
        audioFile: form.audioFile,
        videoFile: form.videoFile,
        baselineMessages,
        suspectMessages,
        financialContext,
      });
      setReport(result);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <header className="page-header">
        <h1>Deepfake Shield</h1>
        <p className="subtitle">
          Detects synthetic-media risk signals in corporate meetings — voice cloning, video
          face-swap, and text style drift — and flags requests that need independent verification.
        </p>
      </header>

      <form className="analysis-form" onSubmit={handleSubmit}>
        <div className="form-grid">
          <div className="field">
            <label>Meeting audio (.wav)</label>
            <input
              type="file"
              accept="audio/*"
              onChange={(e) => updateField("audioFile", e.target.files?.[0] || null)}
            />
          </div>
          <div className="field">
            <label>Meeting video (.mp4)</label>
            <input
              type="file"
              accept="video/*"
              onChange={(e) => updateField("videoFile", e.target.files?.[0] || null)}
            />
          </div>
        </div>

        <div className="form-grid">
          <div className="field">
            <label>Baseline messages (one per line — this person's known prior communications)</label>
            <textarea
              rows={5}
              value={form.baselineText}
              onChange={(e) => updateField("baselineText", e.target.value)}
            />
          </div>
          <div className="field">
            <label>Suspect messages (one per line — messages from this meeting/thread)</label>
            <textarea
              rows={5}
              value={form.suspectText}
              onChange={(e) => updateField("suspectText", e.target.value)}
            />
          </div>
        </div>

        <div className="field-inline">
          <label>
            <input
              type="checkbox"
              checked={form.isFinancial}
              onChange={(e) => updateField("isFinancial", e.target.checked)}
            />
            This meeting includes a financial transfer request
          </label>
          {form.isFinancial && (
            <>
              <input
                type="number"
                placeholder="Amount (USD)"
                value={form.amount}
                onChange={(e) => updateField("amount", e.target.value)}
              />
              <input
                type="text"
                placeholder="Destination note"
                value={form.destinationNote}
                onChange={(e) => updateField("destinationNote", e.target.value)}
              />
            </>
          )}
        </div>

        <div className="actions">
          <button type="button" className="secondary" onClick={() => loadDemoScenario(setForm)}>
            Load Hong Kong demo scenario
          </button>
          <button type="submit" disabled={loading}>
            {loading ? "Analyzing…" : "Analyze meeting"}
          </button>
        </div>
      </form>

      {error && <div className="error-banner">{error}</div>}

      {report && (
        <section className="report">
          <div className="report-header">
            <RiskBadge verdict={report.verdict} />
            <div className="score-summary">
              <strong>{report.total_score}</strong> / {report.max_possible_score} pts (
              {Math.round(report.risk_ratio * 100)}%)
            </div>
          </div>
          <p className="alert-message">{report.alert_message}</p>

          {report.recommended_actions.length > 0 && (
            <div className="recommended-actions">
              <h3>Recommended actions (advisory only — a human makes the final call)</h3>
              <ul>
                {report.recommended_actions.map((action) => (
                  <li key={action}>{action}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="modality-grid">
            <ModalityCard title="Voice / Audio" result={report.audio} />
            <ModalityCard title="Video" result={report.video} />
            <ModalityCard title="Text style" result={report.text} />
          </div>
        </section>
      )}
    </div>
  );
}
