export default function ModalityCard({ title, result }) {
  if (!result) {
    return (
      <div className="modality-card modality-card-empty">
        <h3>{title}</h3>
        <p className="muted">Not analyzed for this meeting.</p>
      </div>
    );
  }

  const pct = Math.round(result.synthetic_confidence * 100);

  return (
    <div className="modality-card">
      <div className="modality-header">
        <h3>{title}</h3>
        <span className="modality-points">
          {result.rubric_points} / {result.rubric_weight} pts
        </span>
      </div>
      <div className="meter">
        <div className="meter-fill" style={{ width: `${pct}%` }} />
      </div>
      <p className="modality-summary">{result.summary}</p>
      <ul className="signal-list">
        {result.signals.map((s) => (
          <li key={s.name}>
            <span className="signal-name">{s.name.replace(/_/g, " ")}</span>
            <span className="signal-value">{s.value.toFixed(2)}</span>
            <span className="signal-detail">{s.detail}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
