import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Eye,
  FileImage,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import Lungs3D from "./components/Lungs3D.jsx";

const API_BASE_URL = (
  import.meta.env.VITE_API_URL ||
  (import.meta.env.PROD ? "/api" : "http://localhost:8000")
).replace(/\/+$/, "");

const MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024;
const ACCEPTED_TYPES = ["image/png", "image/jpeg", "image/jpg", "image/webp"];

function renderFormattedExplanation(text) {
  const lines = text.split("\n");
  return lines.map((line, lineIdx) => {
    const parts = line.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g);
    return (
      <React.Fragment key={lineIdx}>
        {parts.map((part, idx) => {
          if (part.startsWith("**") && part.endsWith("**")) {
            return (
              <strong key={idx} className="font-semibold text-slate-900">
                {part.slice(2, -2)}
              </strong>
            );
          }
          if (part.startsWith("*") && part.endsWith("*")) {
            return (
              <em key={idx} className="italic">
                {part.slice(1, -1)}
              </em>
            );
          }
          return <React.Fragment key={idx}>{part}</React.Fragment>;
        })}
        {lineIdx < lines.length - 1 && <br />}
      </React.Fragment>
    );
  });
}

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [viewMode, setViewMode] = useState("overlay"); // "overlay" | "original" | "split"
  const [backendStatus, setBackendStatus] = useState("checking");

  const fileInputRef = useRef(null);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE_URL}/health`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("Unhealthy"))))
      .then((data) => {
        if (!active) return;
        setBackendStatus(data.model_loaded ? "ready" : "degraded");
      })
      .catch(() => {
        if (active) setBackendStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileSelect = useCallback(
    (file) => {
      setError("");
      setResult(null);

      if (!file) return;
      const extOk = /\.(png|jpe?g|webp)$/i.test(file.name);
      if (!ACCEPTED_TYPES.includes(file.type) && !extOk) {
        setError("Unsupported file format. Please upload a PNG, JPG, JPEG, or WEBP chest X-ray.");
        return;
      }
      if (file.size > MAX_FILE_SIZE_BYTES) {
        setError("File is too large (max 15 MB). Please choose a smaller chest X-ray image.");
        return;
      }

      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setViewMode("overlay");
    },
    [previewUrl]
  );

  const onDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFileSelect(file);
  };

  const onDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const onDragLeave = () => {
    setIsDragging(false);
  };

  const handleReset = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl("");
    setResult(null);
    setError("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data.detail || `Server returned ${response.status}`);
      }

      setResult(data);
      setBackendStatus("ready");
    } catch (err) {
      const msg = err?.message || "";
      if (msg === "Failed to fetch" || err instanceof TypeError) {
        setBackendStatus("offline");
        setError(
          `Cannot reach the screening backend at ${API_BASE_URL}. Confirm the FastAPI server is running on port 8000.`
        );
      } else {
        setError(
          msg ||
            "Could not reach the screening backend. Check that the API server is running."
        );
      }
    } finally {
      setLoading(false);
    }
  };

  const confidencePct = result ? Math.round(result.confidence * 1000) / 10 : 0;
  const isTB = result?.label === "TB";

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Medical Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-sky-600 text-white flex items-center justify-center shadow-sm">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-slate-900">
                PneumoScan AI
              </h1>
              <p className="text-xs text-slate-500">
                Tuberculosis Chest X-Ray Screening &amp; Grad-CAM Explainability
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border font-medium ${
                backendStatus === "ready"
                  ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                  : backendStatus === "checking"
                  ? "bg-slate-100 text-slate-600 border-slate-200"
                  : "bg-amber-50 text-amber-700 border-amber-200"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  backendStatus === "ready"
                    ? "bg-emerald-500"
                    : backendStatus === "checking"
                    ? "bg-slate-400 animate-pulse"
                    : "bg-amber-500"
                }`}
              />
              {backendStatus === "ready"
                ? "Model Ready"
                : backendStatus === "checking"
                ? "Checking API..."
                : backendStatus === "degraded"
                ? "Model Missing"
                : "API Offline"}
            </span>
          </div>
        </div>
      </header>

      {/* Mandatory Medical Disclaimer Banner */}
      <div className="bg-amber-50 border-b border-amber-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-2.5 flex items-center gap-2.5 text-xs sm:text-sm text-amber-900">
          <ShieldAlert className="h-4 w-4 text-amber-600 shrink-0" />
          <p>
            <strong className="font-semibold">
              Screening aid only, not a medical diagnosis.
            </strong>{" "}
            Always consult a qualified radiologist or physician and confirm with standard laboratory testing (e.g., sputum microscopy / GeneXpert).
          </p>
        </div>
      </div>

      {/* Main Content Grid */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 lg:py-8">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Column: Upload & Image / Grad-CAM Viewer */}
          <section className="lg:col-span-7 space-y-6">
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 sm:p-6">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    1. Upload Chest X-Ray
                  </h2>
                  <p className="text-xs text-slate-500">
                    Frontal PA/AP chest radiograph (PNG, JPG, WEBP · up to 15 MB)
                  </p>
                </div>
                {selectedFile && (
                  <button
                    type="button"
                    onClick={handleReset}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 px-2.5 py-1.5 rounded-lg border border-slate-200 hover:bg-slate-50 transition"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    Reset
                  </button>
                )}
              </div>

              {!previewUrl ? (
                <div
                  onDrop={onDrop}
                  onDragOver={onDragOver}
                  onDragLeave={onDragLeave}
                  onClick={() => fileInputRef.current?.click()}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      fileInputRef.current?.click();
                    }
                  }}
                  className={`border-2 border-dashed rounded-xl p-10 text-center cursor-pointer transition ${
                    isDragging
                      ? "border-sky-500 bg-sky-50/70"
                      : "border-slate-300 hover:border-sky-400 hover:bg-slate-50/80"
                  }`}
                >
                  <UploadCloud className="h-11 w-11 mx-auto text-sky-600 mb-3" />
                  <p className="text-sm font-medium text-slate-800">
                    Drag &amp; drop a chest X-ray here, or{" "}
                    <span className="text-sky-600 underline">browse files</span>
                  </p>
                  <p className="text-xs text-slate-500 mt-1.5">
                    Processed securely on the screening API for TB prediction and Grad-CAM heatmaps
                  </p>
                </div>
              ) : (
                <div className="space-y-4">
                  {/* View Mode Switcher when Grad-CAM is ready */}
                  {result?.gradcam_image && (
                    <div className="flex flex-wrap items-center justify-between gap-2 bg-slate-100 p-1.5 rounded-xl">
                      <div className="flex items-center gap-1">
                        {[
                          { id: "overlay", label: "Grad-CAM Overlay" },
                          { id: "original", label: "Original X-Ray" },
                          { id: "split", label: "Side-by-Side" },
                        ].map((tab) => (
                          <button
                            key={tab.id}
                            type="button"
                            onClick={() => setViewMode(tab.id)}
                            className={`px-3 py-1.5 text-xs font-medium rounded-lg transition ${
                              viewMode === tab.id
                                ? "bg-white text-slate-900 shadow-sm"
                                : "text-slate-600 hover:text-slate-900"
                            }`}
                          >
                            {tab.label}
                          </button>
                        ))}
                      </div>
                      <span className="text-[11px] text-slate-500 px-2 flex items-center gap-1">
                        <Eye className="h-3.5 w-3.5" />
                        Warm colors = higher model attention
                      </span>
                    </div>
                  )}

                  {/* Image Preview / Grad-CAM Display */}
                  {viewMode === "split" && result?.gradcam_image ? (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <div className="rounded-xl overflow-hidden bg-slate-950 border border-slate-800">
                        <div className="px-3 py-1.5 text-[11px] font-medium text-slate-300 bg-slate-900 border-b border-slate-800">
                          Original X-Ray
                        </div>
                        <img
                          src={previewUrl}
                          alt="Uploaded chest X-ray"
                          className="w-full h-72 object-contain"
                        />
                      </div>
                      <div className="rounded-xl overflow-hidden bg-slate-950 border border-slate-800">
                        <div className="px-3 py-1.5 text-[11px] font-medium text-slate-300 bg-slate-900 border-b border-slate-800">
                          Grad-CAM Heatmap
                        </div>
                        <img
                          src={result.gradcam_image}
                          alt="Grad-CAM heatmap overlay"
                          className="w-full h-72 object-contain"
                        />
                      </div>
                    </div>
                  ) : (
                    <div className="rounded-xl overflow-hidden bg-slate-950 border border-slate-800 flex items-center justify-center">
                      <img
                        src={
                          viewMode === "overlay" && result?.gradcam_image
                            ? result.gradcam_image
                            : previewUrl
                        }
                        alt={
                          viewMode === "overlay" && result?.gradcam_image
                            ? "Grad-CAM heatmap overlay"
                            : "Uploaded chest X-ray preview"
                        }
                        className="max-h-[400px] w-full object-contain"
                      />
                    </div>
                  )}

                  {/* File info & Analyze Action */}
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-1">
                    <div className="flex items-center gap-2 text-xs text-slate-600 truncate">
                      <FileImage className="h-4 w-4 text-slate-400 shrink-0" />
                      <span className="truncate font-medium">
                        {selectedFile?.name}
                      </span>
                      <span className="text-slate-400">
                        ({(selectedFile.size / 1024).toFixed(0)} KB)
                      </span>
                    </div>

                    <button
                      type="button"
                      disabled={loading}
                      onClick={handleAnalyze}
                      className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl bg-sky-600 hover:bg-sky-700 disabled:bg-sky-400 text-white text-sm font-semibold shadow-sm transition"
                    >
                      {loading ? (
                        <>
                          <Loader2 className="h-4 w-4 animate-spin" />
                          Analyzing X-Ray...
                        </>
                      ) : (
                        <>
                          <Sparkles className="h-4 w-4" />
                          {result ? "Re-run Screening" : "Run TB Screening"}
                        </>
                      )}
                    </button>
                  </div>
                </div>
              )}

              <input
                ref={fileInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp"
                className="hidden"
                onChange={(e) => handleFileSelect(e.target.files?.[0])}
              />

              {error && (
                <div className="mt-4 rounded-xl bg-red-50 border border-red-200 p-3.5 flex items-start gap-2.5 text-sm text-red-800">
                  <AlertTriangle className="h-4 w-4 text-red-600 shrink-0 mt-0.5" />
                  <span>{error}</span>
                </div>
              )}
            </div>

            {/* AI Explanation Card */}
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 sm:p-6">
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-sky-600" />
                  AI Plain-Language Explanation &amp; Next Steps
                </h2>
                {result && (
                  <span className="text-[11px] font-medium px-2 py-0.5 rounded-md bg-slate-100 text-slate-600">
                    {result.explanation_source === "openrouter"
                      ? result.model_used
                      : "Clinical Fallback Guidance"}
                  </span>
                )}
              </div>

              {loading ? (
                <div className="space-y-2.5 py-2 animate-pulse">
                  <div className="h-3.5 bg-slate-200 rounded w-5/6" />
                  <div className="h-3.5 bg-slate-200 rounded w-full" />
                  <div className="h-3.5 bg-slate-200 rounded w-4/6" />
                </div>
              ) : result ? (
                <div className="text-sm text-slate-700 leading-relaxed">
                  {renderFormattedExplanation(result.explanation)}
                </div>
              ) : (
                <p className="text-sm text-slate-500">
                  Upload a chest X-ray and click{" "}
                  <span className="font-medium text-slate-700">
                    Run TB Screening
                  </span>{" "}
                  to generate an AI explanation powered by NVIDIA Nemotron via
                  OpenRouter.
                </p>
              )}
            </div>
          </section>

          {/* Right Column: Result Card + Interactive 3D Lungs */}
          <aside className="lg:col-span-5 space-y-6">
            {/* Screening Result Card */}
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 sm:p-6">
              <h2 className="text-base font-semibold text-slate-900 mb-4">
                2. Screening Result
              </h2>

              {loading ? (
                <div className="py-8 text-center text-slate-500 text-sm flex flex-col items-center gap-2">
                  <Loader2 className="h-7 w-7 animate-spin text-sky-600" />
                  <span>Computing CNN prediction &amp; Grad-CAM heatmap...</span>
                </div>
              ) : result ? (
                <div className="space-y-4">
                  <div
                    className={`rounded-xl p-4 border flex items-center justify-between ${
                      isTB
                        ? "bg-red-50 border-red-200 text-red-900"
                        : "bg-emerald-50 border-emerald-200 text-emerald-900"
                    }`}
                  >
                    <div className="flex items-center gap-3">
                      {isTB ? (
                        <AlertTriangle className="h-7 w-7 text-red-600 shrink-0" />
                      ) : (
                        <CheckCircle2 className="h-7 w-7 text-emerald-600 shrink-0" />
                      )}
                      <div>
                        <p className="text-xs uppercase tracking-wider font-semibold opacity-75">
                          Prediction
                        </p>
                        <p className="text-xl font-bold">
                          {isTB ? "TB Detected" : "Normal"}
                        </p>
                      </div>
                    </div>

                    <div className="text-right">
                      <p className="text-xs opacity-75">Confidence</p>
                      <p className="text-xl font-bold">{confidencePct}%</p>
                    </div>
                  </div>

                  {/* Confidence Bar */}
                  <div>
                    <div className="flex justify-between text-xs font-medium text-slate-600 mb-1.5">
                      <span>Model Confidence</span>
                      <span>{confidencePct}%</span>
                    </div>
                    <div className="w-full h-3 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${
                          isTB ? "bg-red-500" : "bg-emerald-500"
                        }`}
                        style={{ width: `${Math.min(100, Math.max(2, confidencePct))}%` }}
                      />
                    </div>
                    <p className="mt-2 text-xs text-slate-500">
                      Raw TB probability score:{" "}
                      <span className="font-mono font-medium text-slate-700">
                        {(result.tb_probability * 100).toFixed(1)}%
                      </span>
                    </p>
                  </div>

                  <div className="rounded-lg bg-slate-50 border border-slate-200 px-3 py-2 text-xs text-slate-600">
                    {result.disclaimer}
                  </div>
                </div>
              ) : (
                <div className="py-8 text-center rounded-xl bg-slate-50 border border-dashed border-slate-200">
                  <p className="text-sm font-medium text-slate-600">
                    No scan analyzed yet
                  </p>
                  <p className="text-xs text-slate-400 mt-1">
                    Classification label and confidence score will appear here
                  </p>
                </div>
              )}
            </div>

            {/* Interactive 3D Lungs Card */}
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 sm:p-6 min-h-[390px] flex flex-col">
              <Lungs3D prediction={result?.label || null} />
            </div>
          </aside>
        </div>
      </main>
    </div>
  );
}
