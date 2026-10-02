import { useState, useEffect } from "react";
import { getResults, getCurve } from "../api";
import LightCurveChart from "./LightCurveChart";

const TYPE_COLORS = {
  transit: "bg-blue-500/30 text-blue-300 border-blue-500/30",
  flare: "bg-orange-500/30 text-orange-300 border-orange-500/30",
  eclipse: "bg-purple-500/30 text-purple-300 border-purple-500/30",
  multi_flare: "bg-yellow-500/30 text-yellow-300 border-yellow-500/30",
  unknown: "bg-gray-500/30 text-gray-300 border-gray-500/30",
};

function getScoreColor(score) {
  if (score > 0.7) return "text-red-400";
  if (score > 0.4) return "text-yellow-400";
  return "text-green-400";
}

function getScoreBg(score) {
  if (score > 0.7) return "bg-red-500/30";
  if (score > 0.4) return "bg-yellow-500/30";
  return "bg-green-500/30";
}

function ScoreBar({ score }) {
  return (
    <div className="flex items-center gap-3 w-full max-w-xs">
      <div className="w-24 h-2 bg-gray-700 rounded-full overflow-hidden">
        <div
          className={`h-full ${getScoreBg(score)} transition-all duration-300`}
          style={{ width: `${score * 100}%` }}
        ></div>
      </div>
      <span className={`${getScoreColor(score)} font-mono text-sm w-10 text-right`}>
        {score.toFixed(4)}
      </span>
    </div>
  );
}

function TypeBadge({ type }) {
  if (!type) return <span className="text-gray-500 text-xs">—</span>;
  return (
    <span className={`px-2 py-1 rounded text-xs border ${TYPE_COLORS[type] || TYPE_COLORS.unknown}`}>
      {type}
    </span>
  );
}

export default function ResultsTable() {
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(true);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState(50);
  const [search, setSearch] = useState("");
  const [minScore, setMinScore] = useState(0);
  const [maxScore, setMaxScore] = useState(1);
  const [typeFilter, setTypeFilter] = useState("");
  const [modalFile, setModalFile] = useState(null);

  const fetchResults = async () => {
    setLoading(true);
    try {
      // Fetch more results to filter client-side for search/type
      const data = await getResults(500, 0, minScore);
      setTotal(data.length);
      setResults(data);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchResults();
  }, [minScore]);

  // Filter results
  const filtered = results.filter(r => {
    if (search && !r.filepath.toLowerCase().includes(search.toLowerCase())) return false;
    if (r.anomaly_score < minScore || r.anomaly_score > maxScore) return false;
    if (typeFilter && r.classified_type !== typeFilter) return false;
    return true;
  });

  const paginated = filtered.slice(page * pageSize, (page + 1) * pageSize);
  const totalPages = Math.ceil(filtered.length / pageSize);

  const handleViewCurve = (filepath) => {
    setModalFile(filepath);
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="animate-spin rounded-full h-12 w-12 border-4 border-indigo-400 border-t-transparent"></div>
      </div>
    );
  }

  if (filtered.length === 0) {
    return (
      <div className="bg-gray-800 rounded-xl p-8 text-center text-gray-400">
        No results found. Run anomaly_scoring_v3.py first or adjust filters.
      </div>
    );
  }

  return (
    <div className="bg-gray-900 rounded-xl border border-gray-700 overflow-hidden">
      {/* Filter Bar */}
      <div className="p-4 border-b border-gray-700 bg-gray-800/50">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <div>
            <label className="block text-xs text-gray-400 mb-1">Search Filepath</label>
            <input
              type="text"
              value={search}
              onChange={e => { setSearch(e.target.value); setPage(0); }}
              placeholder="Filter by filename..."
              className="w-full bg-gray-700 border border-gray-600 rounded px-3 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-indigo-400"
            />
          </div>
          <div>
            <label className="block text-xs text-gray-400 mb-1">Score Range</label>
            <div className="flex items-center gap-2">
              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={minScore}
                onChange={e => { setMinScore(parseFloat(e.target.value)); setPage(0); }}
                className="flex-1 accent-indigo-400"
              />
              <span className="text-xs text-gray-400 w-10">{minScore.toFixed(2)}</span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={maxScore}
                onChange={e => { setMaxScore(parseFloat(e.target.value)); setPage(0); }}
                className="flex-1 accent-indigo-400"
              />
              <span className="text-xs text-gray-400 w-10">{maxScore.toFixed(2)}</span>
            </div>
          </div>
          <div>
            <label className="block text-xs text-gray-400 mb-1">Type</label>
            <select
              value={typeFilter}
              onChange={e => { setTypeFilter(e.target.value); setPage(0); }}
              className="w-full bg-gray-700 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:ring-2 focus:ring-indigo-400"
            >
              <option value="">All Types</option>
              <option value="transit">Transit</option>
              <option value="flare">Flare</option>
              <option value="eclipse">Eclipse</option>
              <option value="multi_flare">Multi-Flare</option>
              <option value="unknown">Unknown</option>
            </select>
          </div>
          <div>
            <label className="block text-xs text-gray-400 mb-1">Page Size</label>
            <select
              value={pageSize}
              onChange={e => { setPageSize(parseInt(e.target.value)); setPage(0); }}
              className="w-full bg-gray-700 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:ring-2 focus:ring-indigo-400"
            >
              <option value="25">25</option>
              <option value="50">50</option>
              <option value="100">100</option>
            </select>
          </div>
        </div>
      </div>

      {/* Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left">
          <thead className="bg-gray-800 border-b border-gray-700">
            <tr>
              <th className="p-3 text-xs font-bold text-gray-400 uppercase tracking-wider w-16">Rank</th>
              <th className="p-3 text-xs font-bold text-gray-400 uppercase tracking-wider">Filepath</th>
              <th className="p-3 text-xs font-bold text-gray-400 uppercase tracking-wider w-40">Score</th>
              <th className="p-3 text-xs font-bold text-gray-400 uppercase tracking-wider w-32">Type</th>
              <th className="p-3 text-xs font-bold text-gray-400 uppercase tracking-wider w-16">Planet?</th>
              <th className="p-3 text-xs font-bold text-gray-400 uppercase tracking-wider w-24">Period (days)</th>
              <th className="p-3 text-xs font-bold text-gray-400 uppercase tracking-wider w-24">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-800">
            {paginated.map((row) => (
              <tr key={row.filepath} className="hover:bg-gray-800/50 transition-colors">
                <td className="p-3 text-gray-300 font-mono text-sm">#{row.rank}</td>
                <td className="p-3 text-gray-100 font-mono text-sm truncate max-w-xs" title={row.filepath}>
                  {row.filepath}
                </td>
                <td className="p-3">
                  <ScoreBar score={row.anomaly_score} />
                </td>
                <td className="p-3">
                  <TypeBadge type={row.classified_type} />
                </td>
                <td className="p-3 text-center">
                  {row.is_planet_candidate && <span className="text-yellow-300 text-xl">★</span>}
                </td>
                <td className="p-3 text-gray-400 font-mono text-sm">
                  {row.best_period_days ? row.best_period_days.toFixed(2) : "—"}
                </td>
                <td className="p-3">
                  <button
                    onClick={() => handleViewCurve(row.filepath)}
                    className="px-3 py-1 text-xs bg-indigo-600 hover:bg-indigo-500 text-white rounded transition-colors"
                  >
                    View Curve
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      <div className="p-4 border-t border-gray-700 bg-gray-800/50 flex items-center justify-between">
        <p className="text-sm text-gray-400">
          Showing {page * pageSize + 1}–{Math.min((page + 1) * pageSize, filtered.length)} of {filtered.length}
        </p>
        <div className="flex gap-2">
          <button
            onClick={() => setPage(p => Math.max(0, p - 1))}
            disabled={page === 0}
            className="px-3 py-1 text-sm bg-gray-700 hover:bg-gray-600 disabled:opacity-50 disabled:cursor-not-allowed rounded border border-gray-600 text-gray-300"
          >
            Previous
          </button>
          <span className="px-3 py-1 text-sm text-gray-300 flex items-center">
            Page {page + 1} / {totalPages || 1}
          </span>
          <button
            onClick={() => setPage(p => Math.min(totalPages - 1, p + 1))}
            disabled={page >= totalPages - 1}
            className="px-3 py-1 text-sm bg-gray-700 hover:bg-gray-600 disabled:opacity-50 disabled:cursor-not-allowed rounded border border-gray-600 text-gray-300"
          >
            Next
          </button>
        </div>
      </div>

      {/* Modal for Light Curve Chart */}
      {modalFile && (
        <div className="fixed inset-0 bg-black/80 flex items-center justify-center z-50 p-4" onClick={() => setModalFile(null)}>
          <div className="bg-gray-900 rounded-xl border border-gray-700 max-w-4xl w-full max-h-[90vh] overflow-y-auto" onClick={e => e.stopPropagation()}>
            <div className="p-4 border-b border-gray-700 flex items-center justify-between sticky top-0 bg-gray-900 rounded-t-xl">
              <h3 className="text-indigo-400 font-bold">{modalFile}</h3>
              <button onClick={() => setModalFile(null)} className="text-gray-400 hover:text-white text-2xl leading-none">&times;</button>
            </div>
            <div className="p-4">
              <LightCurveChart filepath={modalFile} />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}