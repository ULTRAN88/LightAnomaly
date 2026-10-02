import { useState, useEffect, useRef } from "react";
import { getCurve } from "../api";

export default function PhaseFoldChart({ filepath, period_days }) {
  const [data, setData]     = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError]   = useState(null);
  const plotRef = useRef(null);

  useEffect(() => {
    if (!filepath || !period_days) return;
    getCurve(filepath)
      .then(res => { setData(res); setLoading(false); })
      .catch(e  => { setError(e.message); setLoading(false); });
  }, [filepath, period_days]);

  useEffect(() => {
    if (!data || !plotRef.current) return;

    const original = data.original;
    const dt       = 0.020833;
    const time     = original.map((_, i) => i * dt);
    const phase    = time.map(t => (t / period_days) % 1.0);

    const combined = phase.map((p, i) => ({ phase: p, flux: original[i] }));
    combined.sort((a, b) => a.phase - b.phase);
    const phaseSorted = combined.map(c => c.phase);
    const fluxSorted  = combined.map(c => c.flux);

    // Bin into 50 bins
    const nBins    = 50;
    const binEdges = Array.from({ length: nBins + 1 }, (_, i) => i / nBins);
    const binCenters = binEdges.slice(0, -1).map((e, i) => (e + binEdges[i + 1]) / 2);
    const binnedFlux = [];

    for (let i = 0; i < nBins; i++) {
      const pts = fluxSorted.filter((_, idx) =>
        phaseSorted[idx] >= binEdges[i] &&
        (i === nBins - 1 ? phaseSorted[idx] <= binEdges[i+1] : phaseSorted[idx] < binEdges[i+1])
      );
      binnedFlux.push(pts.length > 0 ? pts.reduce((a,b) => a+b, 0) / pts.length : null);
    }

    // Fill nulls by linear interp
    for (let i = 0; i < nBins; i++) {
      if (binnedFlux[i] === null) {
        const left  = [...Array(i).keys()].reverse().find(j => binnedFlux[j] !== null);
        const right = [...Array(nBins).keys()].slice(i+1).find(j => binnedFlux[j] !== null);
        if (left !== undefined && right !== undefined) {
          const t = (i - left) / (right - left);
          binnedFlux[i] = binnedFlux[left] * (1-t) + binnedFlux[right] * t;
        } else if (left  !== undefined) binnedFlux[i] = binnedFlux[left];
        else if (right !== undefined)   binnedFlux[i] = binnedFlux[right];
        else binnedFlux[i] = 0;
      }
    }

    const minIdx   = binnedFlux.indexOf(Math.min(...binnedFlux));
    const minPhase = binCenters[minIdx];
    const minFlux  = binnedFlux[minIdx];

    import("plotly.js-dist-min").then(Plotly => {
      Plotly.react(plotRef.current, [
        {
          x: phaseSorted, y: fluxSorted,
          mode: "markers", type: "scattergl",
          marker: { size: 2, color: "rgba(96,165,250,0.3)", line: { width: 0 } },
          name: "Original Points",
        },
        {
          x: binCenters, y: binnedFlux,
          mode: "lines", type: "scatter",
          line: { color: "#fb923c", width: 2 },
          name: "Binned Curve",
        },
        {
          x: [minPhase], y: [minFlux],
          mode: "markers", type: "scatter",
          marker: { size: 12, color: "red", symbol: "star" },
          name: "Min Depth",
        },
      ], {
        title: { text: `Phase-Folded (P = ${period_days.toFixed(3)} days)`, font: { color: "white", size: 14 }, x: 0.5 },
        xaxis: { title: "Phase", color: "white", gridcolor: "#374151", range: [0,1] },
        yaxis: { title: "Normalized Flux", color: "white", gridcolor: "#374151" },
        paper_bgcolor: "#111827",
        plot_bgcolor:  "#1f2937",
        font:   { color: "white" },
        legend: { font: { color: "white", size: 10 }, bgcolor: "rgba(17,24,39,0.8)" },
        height: 400,
        margin: { l: 60, r: 30, t: 50, b: 50 },
      }, { responsive: true, displayModeBar: false });
    });
  }, [data, period_days]);

  if (loading) return (
    <div className="bg-gray-800 rounded-xl p-8 text-center">
      <div className="animate-spin rounded-full h-10 w-10 border-4 border-indigo-400 border-t-transparent mx-auto mb-3"></div>
      <p className="text-gray-400">Loading phase fold...</p>
    </div>
  );

  if (error) return (
    <div className="bg-gray-800 rounded-xl p-8 text-center text-red-400">
      Failed to load: {error}
    </div>
  );

  return (
    <div className="bg-gray-900 rounded-xl p-4">
      <h3 className="text-indigo-400 font-bold text-lg mb-3">
        Phase Fold — P = {period_days.toFixed(3)} days
      </h3>
      <div ref={plotRef} style={{ width: "100%", minHeight: "400px" }} />
    </div>
  );
}