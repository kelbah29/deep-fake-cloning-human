const VERDICT_STYLES = {
  LOW_RISK: { label: "LOW RISK", className: "badge badge-low" },
  MEDIUM_RISK: { label: "MEDIUM RISK", className: "badge badge-medium" },
  HIGH_RISK: { label: "HIGH RISK", className: "badge badge-high" },
};

export default function RiskBadge({ verdict }) {
  const style = VERDICT_STYLES[verdict] || VERDICT_STYLES.LOW_RISK;
  return <span className={style.className}>{style.label}</span>;
}
