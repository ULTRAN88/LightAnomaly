import { useEffect, useState, useRef } from "react";
import { getEmbeddings } from "../api";

export default function EmbeddingScatter() {
  const [points,  setPoints]  = useState([]);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState(null);
  const plotRef = useRef(null);

  useEffect(() => {
    getEmbeddings()
      .then(data => { setPoints(data); setLoading(false); })
      .catch(err  => { setError(err.message); setLoading(false); });
  }, []);

  useEffect(() => {
    if (!points.length || !plotRef.current) return;

    import("plotly.js-dist-min").then(Plotly => {
      const normal  = points.filter(p => !p.is_planet);
      const planets = points.filter(p =>  p.is_planet);

      Plotly.react(plotRef.current, [
        {
          type: "scattergl", mode: "markers", name: "Stars",
          x:    normal.map(p => p.x),
          y:    normal.map(p => p.y),
          text: normal.map(p =>
            `${p.filepath}<br>Score: ${p.anomaly_score?.toFixed(4)}<br>Type: ${p.classified_type || "unknown"}`
          ),
          hovertemplate: "%{text}<extra></extra>",
          marker: {
            size:       normal.map(p => p.anomaly_score > 0.5 ? 5 : 3),
            color:      normal.map(p => p.anomaly_score),
            colorscale: "Plasma",
            showscale:  true,
            colorbar:   {
              title:     "Anomaly Score",
              tickfont:  { color: "white" },
              titlefont: { color: "white" },
            },
            opacity: 0.7,
            line:    { width: 0 },
          },
        },
        {
          type: "scattergl", mode: "markers",
          name: `Confirmed Planets (${planets.length})`,
          x:    planets.map(p => p.x),
          y:    planets.map(p => p.y),
          text: planets.map(p => p.filepath),
          hovertemplate: "★ %{text}<extra></extra>",
          marker: {
            size: 14, color: "gold", symbol: "star",
            line: { width: 1, color: "black" },
          },
        },
      ], {
        title: {
          text: "UMAP Embedding Space — LightAnomaly v3",
          font: { color: "white", size: 16 }, x: 0.5,
        },
        paper_bgcolor: "#111827",
        plot_bgcolor:  "#1f2937",
        font:   { color: "white" },
        xaxis:  { title: "UMAP Dimension 1", color: "white", gridcolor: "#374151" },
        yaxis:  { title: "UMAP Dimension 2", color: "white", gridcolor: "#374151" },
        legend: { font: { color: "white" }, bgcolor: "#1f2937" },
        height: 680,
        margin: { t: 60, l: 60, r: 40, b: 60 },
      }, { responsive: true, displayModeBar: true });
    });
  }, [points]);

  if (loading) return (
    <div className="flex items-center justify-center h-96 text-gray-400">
      <div className="text-center">
        <div className="animate-spin rounded-full h-12 w-12 border-4 border-indigo-400 border-t-transparent mx-auto mb-4"></div>
        <div>Loading embeddings...</div>
        <div className="text-sm text-gray-500 mt-1">First load may take 30–60 seconds</div>
      </div>
    </div>
  );

  if (error) return (
    <div className="bg-red-900 border border-red-700 rounded p-4 text-red-300">
      <div className="font-bold mb-1">Error loading embeddings</div>
      <div className="text-sm">{error}</div>
    </div>
  );

  if (!points.length) return (
    <div className="text-gray-400 p-8 text-center">
      No embeddings found. Run{" "}
      <code className="text-indigo-400">anomaly_scoring_v3.py</code> first.
    </div>
  );

  return (
    <div className="bg-gray-900 rounded-lg p-4">
      <div className="text-gray-400 text-sm mb-3">
        Showing{" "}
        <span className="text-indigo-400">{points.length.toLocaleString()}</span> stars ·{" "}
        <span className="text-yellow-400">
          {points.filter(p => p.is_planet).length}
        </span>{" "}
        confirmed planet hosts (★) · colored by anomaly score
      </div>
      <div ref={plotRef} style={{ width: "100%", minHeight: "680px" }} />
    </div>
  );
}