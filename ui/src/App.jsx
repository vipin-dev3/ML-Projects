import React, { useEffect, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { Highlight, themes } from "prism-react-renderer";
import {
  BarChart3,
  BookOpen,
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Database,
  ExternalLink,
  FileCode2,
  Folder,
  FolderOpen,
  Search,
  Sparkles,
  Table2,
  X,
  ZoomIn,
} from "lucide-react";

const TABS = [
  { id: "notes", label: "Notes", icon: BookOpen },
  { id: "code", label: "Code & Data", icon: Code2 },
  { id: "metrics", label: "Run Results & Metrics", icon: BarChart3 },
];

function formatMetricValue(val, unit) {
  if (val === null || val === undefined) return "—";
  if (typeof val === "number") {
    if (unit === "ratio" && val <= 1.0) {
      return `${(val * 100).toFixed(1)}%`;
    }
    if (Number.isInteger(val)) return String(val);
    return val.toFixed(4).replace(/\.?0+$/, "");
  }
  return String(val);
}

function MetricCard({ label, value, highlight = false }) {
  return (
    <div
      className={`rounded-lg border p-4 transition-colors ${
        highlight
          ? "border-[#b45309]/30 bg-[#fffbf7]"
          : "border-[#e5e7eb] bg-white"
      }`}
    >
      <div className="text-[11px] font-medium uppercase tracking-wider text-[#6b7280]">
        {label}
      </div>
      <div
        className={`mt-1.5 font-mono text-2xl font-semibold tracking-tight ${
          highlight ? "text-[#b45309]" : "text-[#111827]"
        }`}
      >
        {value}
      </div>
    </div>
  );
}

function DataTable({ title, columns, rows }) {
  if (!rows || rows.length === 0) return null;
  return (
    <div className="rounded-lg border border-[#e5e7eb] bg-white overflow-hidden">
      <div className="border-b border-[#e5e7eb] bg-[#f8f9fa] px-4 py-2.5 flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-[#374151]">
          {title}
        </span>
        <span className="font-mono text-[11px] text-[#6b7280]">
          {rows.length} rows
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-[#e5e7eb] bg-white text-[#6b7280]">
              {columns.map((col) => (
                <th key={col.key} className="px-4 py-2.5 font-semibold whitespace-nowrap">
                  {col.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-[#f1f5f9]">
            {rows.map((row, idx) => (
              <tr key={idx} className="hover:bg-[#f8f9fa]/70">
                {columns.map((col) => (
                  <td
                    key={col.key}
                    className={`px-4 py-2 whitespace-nowrap ${
                      col.mono ? "font-mono text-[#111827]" : "text-[#374151]"
                    }`}
                  >
                    {col.render ? col.render(row[col.key], row) : String(row[col.key] ?? "—")}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function TopicMetricsDetails({ topic }) {
  const m = topic.metrics;
  if (!m) {
    return (
      <div className="rounded-lg border border-[#e5e7eb] bg-white p-8 text-center text-sm text-[#6b7280]">
        No recorded metrics found for this topic yet.
      </div>
    );
  }

  const secondaryEntries = Object.entries(m.secondary_metrics || {});

  return (
    <div className="space-y-6">
      {/* KPI Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        {m.primary_metric && (
          <MetricCard
            highlight
            label={m.primary_metric.label}
            value={formatMetricValue(m.primary_metric.value, m.primary_metric.unit)}
          />
        )}
        {secondaryEntries.map(([k, v]) => (
          <MetricCard
            key={k}
            label={k}
            value={
              typeof v === "number" && v <= 1 && v >= 0 && !k.toLowerCase().includes("rmse") && !k.toLowerCase().includes("depth") && !k.toLowerCase().includes("k ") && !k.toLowerCase().includes("components")
                ? `${(v * 100).toFixed(1)}%`
                : String(v)
            }
          />
        ))}
      </div>

      {/* Topic-Specific Structured Breakdown Tables */}
      {topic.name === "Linear Regression" && m.housing_regression && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <DataTable
            title="Model Comparison (Housing OLS vs. Ridge vs. Lasso)"
            columns={[
              { key: "model", label: "Model" },
              { key: "r2", label: "Test R²", mono: true },
              { key: "rmse_k", label: "RMSE ($k)", mono: true },
              { key: "mae_k", label: "MAE ($k)", mono: true },
              { key: "cv_r2_mean", label: "5-Fold CV R²", mono: true },
            ]}
            rows={Object.entries(m.housing_regression.models).map(([model, vals]) => ({
              model: model.replaceAll("_", " ").toUpperCase(),
              ...vals,
            }))}
          />
          <DataTable
            title="Feature Coefficients (Sorted by |Std Beta|)"
            columns={[
              { key: "feature", label: "Feature", mono: true },
              { key: "raw_coefficient", label: "Raw Beta", mono: true },
              { key: "standardized_beta", label: "Std Beta*", mono: true },
            ]}
            rows={m.housing_regression.coefficients}
          />
        </div>
      )}

      {topic.name === "Logistic Regression" && m.loan_classification && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <DataTable
            title="Odds Ratios & Log-Odds Impact"
            columns={[
              { key: "feature", label: "Feature", mono: true },
              { key: "log_odds_beta", label: "Log-Odds (Beta)", mono: true },
              { key: "odds_ratio", label: "Odds Ratio exp(Beta)", mono: true },
            ]}
            rows={m.loan_classification.odds_ratios}
          />
          <DataTable
            title="Decision Threshold Trade-Off Sweep"
            columns={[
              { key: "threshold", label: "Threshold", mono: true },
              { key: "precision", label: "Precision", mono: true, render: (v) => `${(v * 100).toFixed(1)}%` },
              { key: "recall", label: "Recall", mono: true, render: (v) => `${(v * 100).toFixed(1)}%` },
              { key: "f1", label: "F1-Score", mono: true, render: (v) => `${(v * 100).toFixed(1)}%` },
            ]}
            rows={m.loan_classification.threshold_sweep}
          />
        </div>
      )}

      {topic.name === "KNN" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <DataTable
            title="5-Fold CV Accuracy Across Odd K Values"
            columns={[
              { key: "k", label: "K Neighbors", mono: true },
              { key: "cv_accuracy", label: "CV Accuracy", mono: true, render: (v) => `${(v * 100).toFixed(1)}%` },
            ]}
            rows={m.k_sweep}
          />
          {m.mystery_query && (
            <div className="rounded-lg border border-[#e5e7eb] bg-white p-5">
              <div className="text-xs font-semibold uppercase tracking-wider text-[#374151] mb-3">
                Query Inspection (145g, 8.5cm)
              </div>
              <dl className="grid grid-cols-2 gap-3 text-sm">
                <div className="rounded border border-[#f1f5f9] bg-[#f8f9fa] p-3">
                  <dt className="text-xs text-[#6b7280]">Prediction</dt>
                  <dd className="font-semibold text-[#0f766e] mt-0.5">{m.mystery_query.prediction}</dd>
                </div>
                <div className="rounded border border-[#f1f5f9] bg-[#f8f9fa] p-3">
                  <dt className="text-xs text-[#6b7280]">Neighbor Votes (K=5)</dt>
                  <dd className="font-mono text-[#111827] mt-0.5">
                    {m.mystery_query.apple_votes} Apple / {m.mystery_query.banana_votes} Banana
                  </dd>
                </div>
              </dl>
            </div>
          )}
        </div>
      )}

      {topic.name === "Decision Tree" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <DataTable
            title="Max-Depth Overfitting Sweep"
            columns={[
              { key: "max_depth", label: "Max Depth", mono: true },
              { key: "train_acc", label: "Train Accuracy", mono: true, render: (v) => `${(v * 100).toFixed(1)}%` },
              { key: "test_acc", label: "Test Accuracy", mono: true, render: (v) => `${(v * 100).toFixed(1)}%` },
            ]}
            rows={m.depth_sweep}
          />
          {m.rules_text && (
            <div className="rounded-lg border border-[#e5e7eb] bg-white overflow-hidden">
              <div className="border-b border-[#e5e7eb] bg-[#f8f9fa] px-4 py-2.5 text-xs font-semibold uppercase tracking-wider text-[#374151]">
                Exported Tree Decision Rules (max_depth=3)
              </div>
              <pre className="p-4 text-xs font-mono text-[#111827] overflow-x-auto leading-relaxed">
                {m.rules_text}
              </pre>
            </div>
          )}
        </div>
      )}

      {topic.name === "Ensemble" && (
        <DataTable
          title="Breast Cancer Benchmark: Single Tree vs. Ensemble Models"
          columns={[
            { key: "model", label: "Model" },
            { key: "train_acc", label: "Train Acc", mono: true, render: (v) => `${(v * 100).toFixed(1)}%` },
            { key: "test_acc", label: "Test Acc", mono: true, render: (v) => `${(v * 100).toFixed(1)}%` },
            { key: "f1", label: "F1-Score", mono: true },
            { key: "roc_auc", label: "ROC-AUC", mono: true },
          ]}
          rows={m.breast_cancer_benchmark}
        />
      )}

      {topic.name === "K-Means Clustering" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <DataTable
            title="Elbow & Silhouette Sweep (K = 2..9)"
            columns={[
              { key: "k", label: "K", mono: true },
              { key: "inertia", label: "Inertia (WCSS)", mono: true },
              { key: "silhouette", label: "Silhouette", mono: true },
              { key: "davies_bouldin", label: "Davies-Bouldin", mono: true },
            ]}
            rows={m.k_sweep}
          />
          <DataTable
            title="Cluster Centroid Profiles (K=4)"
            columns={[
              { key: "cluster", label: "Cluster" },
              { key: "count", label: "Samples", mono: true },
              { key: "share_pct", label: "Share %", mono: true, render: (v) => `${v}%` },
              { key: "income", label: "Income ($k)", mono: true, render: (_, r) => r.centroid?.annual_income_k },
              { key: "spend", label: "Spend Score", mono: true, render: (_, r) => r.centroid?.spending_score_1_100 },
            ]}
            rows={m.cluster_profiles}
          />
        </div>
      )}

      {topic.name === "PCA" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <DataTable
            title="Principal Component Variance Spectrum"
            columns={[
              { key: "component", label: "PC", mono: true },
              { key: "eigenvalue", label: "Eigenvalue", mono: true },
              { key: "explained_variance_ratio", label: "Explained Var", mono: true, render: (v) => `${(v * 100).toFixed(1)}%` },
              { key: "cumulative_variance_ratio", label: "Cumulative Var", mono: true, render: (v) => `${(v * 100).toFixed(1)}%` },
            ]}
            rows={m.spectrum}
          />
          <DataTable
            title="Top Feature Loadings (PC1 & PC2)"
            columns={[
              { key: "feature", label: "Telemetry Feature", mono: true },
              { key: "pc1_loading", label: "PC1 Weight", mono: true },
              { key: "pc2_loading", label: "PC2 Weight", mono: true },
              { key: "norm", label: "Magnitude", mono: true },
            ]}
            rows={m.top_loadings}
          />
        </div>
      )}

      {topic.name === "General" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <DataTable
            title="Polynomial Bias-Variance Sweep (Degree 1..8)"
            columns={[
              { key: "degree", label: "Degree", mono: true },
              { key: "train_rmse", label: "Train RMSE", mono: true },
              { key: "test_rmse", label: "Test RMSE", mono: true },
            ]}
            rows={m.bias_variance_sweep}
          />
          {m.leakage_audit && m.split_and_imbalance && (
            <div className="rounded-lg border border-[#e5e7eb] bg-white p-5 space-y-3">
              <div className="text-xs font-semibold uppercase tracking-wider text-[#374151]">
                Validation & Data Leakage Diagnostics
              </div>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded border border-[#e5e7eb] bg-[#f8f9fa] p-3">
                  <div className="text-[#6b7280]">Population Default Rate</div>
                  <div className="font-mono text-base font-semibold text-[#111827] mt-0.5">
                    {(m.split_and_imbalance.population_positive_rate * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded border border-[#e5e7eb] bg-[#f8f9fa] p-3">
                  <div className="text-[#6b7280]">Stratified Test Rate</div>
                  <div className="font-mono text-base font-semibold text-[#0f766e] mt-0.5">
                    {(m.split_and_imbalance.stratified_split_test_rate * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded border border-[#e5e7eb] bg-[#f8f9fa] p-3">
                  <div className="text-[#6b7280]">Leaked Scaler Test RMSE</div>
                  <div className="font-mono text-base font-semibold text-[#b45309] mt-0.5">
                    ${m.leakage_audit.leaked_test_rmse_k}k
                  </div>
                </div>
                <div className="rounded border border-[#e5e7eb] bg-[#f8f9fa] p-3">
                  <div className="text-[#6b7280]">Clean Pipeline Test RMSE</div>
                  <div className="font-mono text-base font-semibold text-[#0f766e] mt-0.5">
                    ${m.leakage_audit.proper_test_rmse_k}k
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Charts Gallery */}
      {topic.charts && topic.charts.length > 0 && (
        <div className="space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[#6b7280]">
            Generated Evaluation Figures (outputs/)
          </h3>
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
            {topic.charts.map((chart) => (
              <ChartCard key={chart.url} chart={chart} topicName={topic.name} />
            ))}
          </div>
        </div>
      )}

      {/* Collapsible Raw JSON */}
      <details className="rounded-lg border border-[#e5e7eb] bg-white">
        <summary className="cursor-pointer px-4 py-3 text-xs font-semibold uppercase tracking-wider text-[#374151] hover:bg-[#f8f9fa]">
          Inspect Raw outputs/metrics.json
        </summary>
        <pre className="border-t border-[#e5e7eb] bg-[#f8fafc] p-4 text-xs font-mono text-[#1f2937] overflow-x-auto max-h-96">
          {JSON.stringify(m, null, 2)}
        </pre>
      </details>
    </div>
  );
}

function ChartCard({ chart, topicName }) {
  const [open, setOpen] = useState(false);

  return (
    <>
      <div className="rounded-lg border border-[#e5e7eb] bg-white overflow-hidden">
        <div className="border-b border-[#e5e7eb] bg-[#f8f9fa] px-4 py-2 flex items-center justify-between">
          <span className="font-mono text-xs text-[#374151]">{chart.name}</span>
          <button
            type="button"
            onClick={() => setOpen(true)}
            className="inline-flex items-center gap-1 text-xs font-medium text-[#6b7280] hover:text-[#111827] cursor-pointer"
          >
            <ZoomIn className="w-3.5 h-3.5" />
            Expand
          </button>
        </div>
        <div className="p-3 bg-white">
          <img
            src={chart.url}
            alt={`${topicName} - ${chart.name}`}
            onClick={() => setOpen(true)}
            className="w-full h-auto rounded cursor-zoom-in"
          />
        </div>
      </div>

      {open && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-[1px]"
          onClick={() => setOpen(false)}
        >
          <div
            className="max-w-5xl w-full rounded-xl border border-[#e5e7eb] bg-white shadow-xl overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[#e5e7eb] px-4 py-3 bg-[#f8f9fa]">
              <span className="font-mono text-xs font-medium text-[#111827]">
                {topicName} / outputs/{chart.name}
              </span>
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="rounded-md p-1 text-[#6b7280] hover:bg-[#e5e7eb] hover:text-[#111827] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-4 bg-white">
              <img src={chart.url} alt={chart.name} className="w-full h-auto max-h-[80vh] object-contain mx-auto" />
            </div>
          </div>
        </div>
      )}
    </>
  );
}

function CodeViewer({ topic }) {
  const codeFiles = topic.code_files || [];
  const datasets = topic.datasets || [];
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [viewMode, setViewMode] = useState("code"); // "code" | "data"
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setSelectedIdx(0);
    setViewMode(codeFiles.length > 0 ? "code" : "data");
    setCopied(false);
  }, [topic.id]);

  const activeFile = codeFiles[selectedIdx];

  const handleCopy = async () => {
    if (!activeFile) return;
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored
    }
  };

  return (
    <div className="space-y-4">
      {/* File Switcher Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#e5e7eb] bg-white px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          {codeFiles.map((f, idx) => (
            <button
              key={f.path}
              type="button"
              onClick={() => {
                setViewMode("code");
                setSelectedIdx(idx);
              }}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-mono transition-colors cursor-pointer ${
                viewMode === "code" && selectedIdx === idx
                  ? "bg-[#111827] text-white"
                  : "bg-[#f8f9fa] text-[#374151] border border-[#e5e7eb] hover:bg-[#f3f4f6]"
              }`}
            >
              <FileCode2 className="w-3.5 h-3.5" />
              {f.name}
            </button>
          ))}
          {datasets.length > 0 && (
            <button
              type="button"
              onClick={() => setViewMode("data")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-mono transition-colors cursor-pointer ${
                viewMode === "data"
                  ? "bg-[#0f766e] text-white"
                  : "bg-[#f8f9fa] text-[#374151] border border-[#e5e7eb] hover:bg-[#f3f4f6]"
              }`}
            >
              <Table2 className="w-3.5 h-3.5" />
              Datasets ({datasets.length})
            </button>
          )}
        </div>

        {viewMode === "code" && activeFile && (
          <div className="flex items-center gap-3">
            <span className="font-mono text-[11px] text-[#6b7280]">
              {activeFile.lines} lines
            </span>
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#e5e7eb] bg-[#f8f9fa] px-2.5 py-1 text-xs font-medium text-[#111827] hover:bg-[#f3f4f6] cursor-pointer"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-[#0f766e]" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5 text-[#6b7280]" />
                  Copy
                </>
              )}
            </button>
          </div>
        )}
      </div>

      {/* Code Content */}
      {viewMode === "code" && activeFile && (
        <div className="rounded-lg border border-[#e5e7eb] bg-white overflow-hidden">
          <Highlight theme={themes.github} code={activeFile.content} language="python">
            {({ className, style, tokens, getLineProps, getTokenProps }) => (
              <pre
                className={`${className} overflow-x-auto p-4 text-[12.5px] leading-relaxed`}
                style={{ ...style, backgroundColor: "#ffffff", margin: 0 }}
              >
                {tokens.map((line, i) => (
                  <div key={i} {...getLineProps({ line })} className="table-row">
                    <span className="table-cell select-none pr-4 text-right text-[11px] text-[#9ca3af] w-10">
                      {i + 1}
                    </span>
                    <span className="table-cell">
                      {line.map((token, key) => (
                        <span key={key} {...getTokenProps({ token })} />
                      ))}
                    </span>
                  </div>
                ))}
              </pre>
            )}
          </Highlight>
        </div>
      )}

      {/* Dataset Previews */}
      {viewMode === "data" && (
        <div className="space-y-4">
          {datasets.map((ds) => (
            <div key={ds.path} className="rounded-lg border border-[#e5e7eb] bg-white overflow-hidden">
              <div className="border-b border-[#e5e7eb] bg-[#f8f9fa] px-4 py-2.5 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Database className="w-3.5 h-3.5 text-[#0f766e]" />
                  <span className="font-mono text-xs font-semibold text-[#111827]">{ds.path}</span>
                </div>
                <span className="font-mono text-[11px] text-[#6b7280]">
                  {ds.row_count} rows · {ds.columns.length} columns (showing first {ds.preview_rows.length})
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#e5e7eb] bg-white text-[#6b7280]">
                      {ds.columns.map((c) => (
                        <th key={c} className="px-3.5 py-2 font-mono font-semibold whitespace-nowrap">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#f1f5f9]">
                    {ds.preview_rows.map((r, rIdx) => (
                      <tr key={rIdx} className="hover:bg-[#f8f9fa]">
                        {r.map((cell, cIdx) => (
                          <td key={cIdx} className="px-3.5 py-2 font-mono text-[#1f2937] whitespace-nowrap">
                            {cell}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [manifest, setManifest] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [activeTab, setActiveTab] = useState("notes");
  const [query, setQuery] = useState("");
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch("/repo-manifest.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data) => {
        setManifest(data);
        if (data.topics?.length > 0) {
          setSelectedId(data.topics[0].id);
        }
      })
      .catch((err) => setError(err.message));
  }, []);

  const filteredTopics = useMemo(() => {
    if (!manifest?.topics) return [];
    const q = query.trim().toLowerCase();
    if (!q) return manifest.topics;
    return manifest.topics.filter(
      (t) =>
        t.name.toLowerCase().includes(q) ||
        t.category.toLowerCase().includes(q) ||
        t.datasets.some((d) => d.name.toLowerCase().includes(q))
    );
  }, [manifest, query]);

  const activeTopic = useMemo(() => {
    if (!manifest?.topics) return null;
    return manifest.topics.find((t) => t.id === selectedId) || manifest.topics[0] || null;
  }, [manifest, selectedId]);

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center p-6">
        <div className="max-w-md rounded-lg border border-[#e5e7eb] bg-white p-6 text-sm text-[#374151]">
          <div className="font-semibold text-[#111827] mb-1">Could not load repository manifest</div>
          <p className="font-mono text-xs text-[#b45309]">{error}</p>
        </div>
      </div>
    );
  }

  if (!manifest) {
    return (
      <div className="min-h-screen flex items-center justify-center text-sm text-[#6b7280]">
        Loading repository index…
      </div>
    );
  }

  return (
    <div className="min-h-screen flex flex-col bg-[#f8f9fa] text-[#111827]">
      {/* Top Editorial Masthead */}
      <header className="sticky top-0 z-30 border-b border-[#e5e7eb] bg-white/95 backdrop-blur-sm">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-7 h-7 rounded-md bg-[#111827] text-white flex items-center justify-center font-mono text-xs font-semibold">
              ML
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-semibold text-sm tracking-tight text-[#111827]">
                  {manifest.repository}
                </span>
                <span className="hidden sm:inline-flex items-center gap-1 rounded-full border border-[#e5e7eb] bg-[#f8f9fa] px-2 py-0.5 font-mono text-[11px] text-[#0f766e]">
                  <CheckCircle2 className="w-3 h-3" />
                  {manifest.verified_count}/{manifest.topic_count} Topics Verified
                </span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <a
              href={manifest.github_url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-md border border-[#e5e7eb] bg-white px-3 py-1.5 text-xs font-medium text-[#111827] hover:bg-[#f8f9fa] transition-colors"
            >
              <span>GitHub Repo</span>
              <ExternalLink className="w-3.5 h-3.5 text-[#6b7280]" />
            </a>
          </div>
        </div>
      </header>

      {/* Main Split Workspace */}
      <div className="max-w-[1440px] w-full mx-auto flex-1 grid grid-cols-1 lg:grid-cols-[300px_1fr] gap-0">
        {/* Repository Directory Sidebar */}
        <aside className="border-b lg:border-b-0 lg:border-r border-[#e5e7eb] bg-white p-4 flex flex-col gap-4">
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#6b7280] mb-2">
              Topic Directory
            </div>
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#9ca3af] absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter topics or datasets..."
                className="w-full rounded-md border border-[#e5e7eb] bg-[#f8f9fa] pl-8 pr-3 py-1.5 text-xs text-[#111827] placeholder:text-[#9ca3af] focus:border-[#111827] focus:bg-white focus:outline-none"
              />
            </div>
          </div>

          <nav className="space-y-1.5">
            {filteredTopics.map((topic) => {
              const isSelected = activeTopic?.id === topic.id;
              return (
                <button
                  key={topic.id}
                  type="button"
                  onClick={() => setSelectedId(topic.id)}
                  className={`w-full text-left rounded-lg border px-3 py-2.5 transition-all cursor-pointer ${
                    isSelected
                      ? "border-[#111827] bg-[#f8f9fa]"
                      : "border-transparent hover:border-[#e5e7eb] hover:bg-[#f8f9fa]/60"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      {isSelected ? (
                        <FolderOpen className="w-4 h-4 text-[#b45309] shrink-0" />
                      ) : (
                        <Folder className="w-4 h-4 text-[#6b7280] shrink-0" />
                      )}
                      <span className="font-medium text-sm text-[#111827] truncate">
                        {topic.name}
                      </span>
                    </div>
                    <span className="font-mono text-[10px] rounded border border-[#e5e7eb] bg-white px-1.5 py-0.5 text-[#6b7280] shrink-0">
                      {topic.file_count}f
                    </span>
                  </div>

                  <div className="mt-1.5 pl-6 flex flex-wrap items-center gap-1.5">
                    <span className="text-[11px] text-[#6b7280]">{topic.category}</span>
                  </div>

                  <div className="mt-1.5 pl-6 flex flex-wrap items-center gap-1.5">
                    <span className="inline-flex items-center gap-1 rounded bg-[#ecfdf5] border border-[#a7f3d0] px-1.5 py-0.5 text-[10px] font-medium text-[#065f46]">
                      {topic.status}
                    </span>
                    {topic.datasets?.[0] && (
                      <span className="font-mono text-[10px] rounded bg-[#f3f4f6] px-1.5 py-0.5 text-[#4b5563] truncate max-w-[140px]">
                        {topic.datasets[0].name}
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </nav>
        </aside>

        {/* Interactive Topic Inspector */}
        <main className="p-4 sm:p-6 lg:p-8 min-w-0">
          {activeTopic && (
            <div className="max-w-5xl mx-auto space-y-6">
              {/* Topic Header Card */}
              <div className="rounded-xl border border-[#e5e7eb] bg-white p-5 sm:p-6">
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                  <div>
                    <div className="flex flex-wrap items-center gap-2 mb-2">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-[#b45309]">
                        {activeTopic.category}
                      </span>
                      <span className="text-[#d1d5db]">·</span>
                      <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[#0f766e]">
                        <Sparkles className="w-3 h-3" />
                        Metrics Ready ({activeTopic.status})
                      </span>
                    </div>
                    <h1 className="font-editorial text-2xl sm:text-3xl font-semibold tracking-tight text-[#111827]">
                      {activeTopic.name}/
                    </h1>
                    <div className="mt-2.5 flex flex-wrap items-center gap-2">
                      {activeTopic.datasets.map((d) => (
                        <span
                          key={d.name}
                          className="inline-flex items-center gap-1.5 rounded-md border border-[#e5e7eb] bg-[#f8f9fa] px-2.5 py-1 font-mono text-[11px] text-[#374151]"
                        >
                          <Database className="w-3 h-3 text-[#0f766e]" />
                          {d.name} ({d.row_count} rows)
                        </span>
                      ))}
                      {activeTopic.subprojects?.map((sp) => (
                        <span
                          key={sp}
                          className="inline-flex items-center gap-1 rounded-md border border-[#e5e7eb] bg-[#f8f9fa] px-2.5 py-1 font-mono text-[11px] text-[#4b5563]"
                        >
                          <Folder className="w-3 h-3 text-[#6b7280]" />
                          {sp}/
                        </span>
                      ))}
                    </div>
                  </div>

                  {activeTopic.metrics?.primary_metric && (
                    <div className="rounded-lg border border-[#b45309]/25 bg-[#fffbf7] px-4 py-3 shrink-0">
                      <div className="text-[11px] font-medium uppercase tracking-wider text-[#6b7280]">
                        {activeTopic.metrics.primary_metric.label}
                      </div>
                      <div className="font-mono text-2xl font-semibold text-[#b45309] mt-0.5">
                        {formatMetricValue(
                          activeTopic.metrics.primary_metric.value,
                          activeTopic.metrics.primary_metric.unit
                        )}
                      </div>
                    </div>
                  )}
                </div>

                {/* Inspector Tabs */}
                <div className="mt-6 border-t border-[#e5e7eb] pt-4 flex flex-wrap gap-2">
                  {TABS.map((tab) => {
                    const Icon = tab.icon;
                    const isActive = activeTab === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        onClick={() => setActiveTab(tab.id)}
                        className={`inline-flex items-center gap-2 rounded-md px-3.5 py-2 text-xs font-medium transition-colors cursor-pointer ${
                          isActive
                            ? "bg-[#111827] text-white"
                            : "bg-[#f8f9fa] text-[#4b5563] border border-[#e5e7eb] hover:text-[#111827] hover:bg-[#f3f4f6]"
                        }`}
                      >
                        <Icon className="w-3.5 h-3.5" />
                        {tab.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Tab Panels */}
              {activeTab === "notes" && (
                <article className="rounded-xl border border-[#e5e7eb] bg-white p-6 sm:p-8 prose-swiss">
                  <ReactMarkdown
                    remarkPlugins={[remarkGfm, remarkMath]}
                    rehypePlugins={[rehypeKatex]}
                  >
                    {activeTopic.readme}
                  </ReactMarkdown>
                </article>
              )}

              {activeTab === "code" && <CodeViewer topic={activeTopic} />}

              {activeTab === "metrics" && <TopicMetricsDetails topic={activeTopic} />}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
