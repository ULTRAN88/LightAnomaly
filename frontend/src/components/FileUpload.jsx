import { useState, useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { scoreFile } from "../api";
import LightCurveChart from "./LightCurveChart";

const ACCEPTED_TYPES = {
  "application/fits": [".fits", ".fit"],
  "application/x-npy": [".npy"],
  "text/csv": [".csv"],
};

export default function FileUpload() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [chartData, setChartData] = useState(null);

  const onDrop = useCallback(async (acceptedFiles) => {
    const file = acceptedFiles[0];
    if (!file) return;

    setLoading(true);
    setError(null);
    setResult(null);
    setChartData(null);

    try {
      const res = await scoreFile(file);
      setResult(res);
      // Also fetch the curve data for the chart
      const curveRes = await fetch(`http://localhost:8000/curve/${encodeURIComponent(res.filepath)}`);
      if (curveRes.ok) {
        const curveData = await curveRes.json();
        setChartData(curveData);
      }
    } catch (e) {
      setError(e.response?.data?.detail || e.message || "Upload failed");
    } finally {
      setLoading(false);
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: ACCEPTED_TYPES,
    maxFiles: 1,
  });

  const getScoreColor = (score) => {
    if (score > 0.7) return "text-red-400";
    if (score > 0.4) return "text-yellow-400";
    return "text-green-400";
  };

  const getScoreBg = (score) => {
    if (score > 0.7) return "bg-red-500/30";
    if (score > 0.4) return "bg-yellow-500/30";
    return "bg-green-500/30";
  };

  const getTypeBadge = (type) => {
    const colors = {
      transit: "bg-blue-500/30 text-blue-300",
      flare: "bg-orange-500/30 text-orange-300",
      eclipse: "bg-purple-500/30 text-purple-300",
      multi_flare: "bg-yellow-500/30 text-yellow-300",
      unknown: "bg-gray-500/30 text-gray-300",
    };
    return colors[type] || colors.unknown;
  };

  const handleReset = () => {
    setResult(null);
    setError(null);
    setChartData(null);
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <h1 className="text-3xl font-bold text-indigo-400">Upload Light Curve</h1>
      <p className="text-gray-400">Drag and drop a .fits, .npy, or .csv file to score it</p>

      {/* Dropzone */}
      <div
        {...getRootProps()}
        className={`border-2 border-dashed rounded-xl p-12 text-center transition-colors ${
          isDragActive
            ? "border-indigo-400 bg-indigo-500/10"
            : "border-gray-600 hover:border-gray-400"
        }`}
      >
        <input {...getInputProps()} />
        <div className="space-y-3">
          <svg className="mx-auto h-12 w-12 text-gray-500" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
          </svg>
          <p className="text-gray-300 text-lg">
            {isDragActive ? "Drop the file here..." : "Drag & drop a file here, or click to select"}
          </p>
          <p className="text-gray-500 text-sm">Supports: .fits, .fit, .npy, .csv</p>
        </div>
      </div>

      {loading && (
        <div className="flex items-center justify-center gap-4 py-8">
          <div className="animate-spin rounded-full h-10 w-10 border-4 border-indigo-400 border-t-transparent"></div>
          <span className="text-gray-300">Scoring light curve...</span>
        </div>
      )}

      {error && (
        <div className="bg-red-500/20 border border-red-500/30 rounded-lg p-4 text-red-300">
          {error}
        </div>
      )}

      {result && (
        <div className="bg-gray-900 rounded-xl border border-gray-700 p-6 space-y-6">
          <div className="flex items-center justify-between">
            <h2 className="text-xl font-bold text-indigo-400">Result</h2>
            <button
              onClick={handleReset}
              className="text-gray-400 hover:text-white text-sm px-3 py-1 rounded border border-gray-600 hover:border-gray-400"
            >
              Upload Another
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {/* Anomaly Score */}
            <div className="bg-gray-800 rounded-lg p-6 text-center">
              <p className="text-gray-400 text-sm mb-2">Anomaly Score</p>
              <p className={`${getScoreColor(result.anomaly_score)} text-5xl font-bold`}>
                {result.anomaly_score.toFixed(4)}
              </p>
              <div className="w-full h-3 bg-gray-700 rounded-full mt-4 overflow-hidden">
                <div
                  className={`h-full ${getScoreBg(result.anomaly_score)} transition-all duration-500`}
                  style={{ width: `${result.anomaly_score * 100}%` }}
                ></div>
              </div>
              <p className="text-gray-500 text-xs mt-2">
                {result.anomaly_score > 0.7 ? "HIGH" : result.anomaly_score > 0.4 ? "MEDIUM" : "LOW"}
              </p>
            </div>

            {/* Classified Type */}
            <div className="bg-gray-800 rounded-lg p-6 text-center">
              <p className="text-gray-400 text-sm mb-2">Classified Type</p>
              <span className={`px-4 py-2 rounded-lg text-lg font-bold ${getTypeBadge(result.classified_type)}`}>
                {result.classified_type?.toUpperCase() || "UNKNOWN"}
              </span>
            </div>

            {/* Confidence */}
            <div className="bg-gray-800 rounded-lg p-6 text-center">
              <p className="text-gray-400 text-sm mb-2">Confidence</p>
              <p className="text-5xl font-bold text-indigo-400">
                {(result.confidence * 100).toFixed(1)}%
              </p>
            </div>
          </div>

          <div className="border-t border-gray-700 pt-4">
            <p className="text-gray-400 text-sm mb-2">Reconstruction Error: <span className="text-gray-200 font-mono">{result.recon_error.toExponential(4)}</span></p>
            {result.rank_estimate && (
              <p className="text-gray-400 text-sm">Estimated Rank: <span className="text-gray-200 font-mono">#{result.rank_estimate}</span></p>
            )}
          </div>

          {/* Light Curve Chart */}
          <LightCurveChart
            filepath={result.filepath}
            data={chartData}
          />
        </div>
      )}
    </div>
  );
}