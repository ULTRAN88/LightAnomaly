import { useState, useEffect } from "react";
import { getHealth, getResults } from "../api";

export default function Dashboard() {
  const [health, setHealth] = useState(null);
  const [topResults, setTopResults] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [h, r] = await Promise.all([getHealth(), getResults(5, 0, 0)]);
        setHealth(h);
        setTopResults(r);
      } catch (e) {
        console.error(e);
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, []);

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

  // Count types from top 100
  const [typeCounts, setTypeCounts] = useState({ transit: 0, flare: 0, eclipse: 0, multi_flare: 0, unknown: 0 });

  useEffect(() => {
    const fetchTop100 = async () => {
      try {
        const r = await getResults(100, 0, 0);
        const counts = { transit: 0, flare: 0, eclipse: 0, multi_flare: 0, unknown: 0 };
        r.forEach(item => {
          if (item.classified_type && counts[item.classified_type] !== undefined) {
            counts[item.classified_type]++;
          } else {
            counts.unknown++;
          }
        });
        setTypeCounts(counts);
      } catch (e) {
        console.error(e);
      }
    };
    fetchTop100();
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="animate-spin rounded-full h-12 w-12 border-4 border-indigo-400 border-t-transparent"></div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Model Status Card */}
      <div className="bg-gray-900 rounded-xl p-6 border border-gray-700">
        <h2 className="text-indigo-400 font-bold text-xl mb-4">Model Status</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="flex items-center gap-3">
            <div className={`w-4 h-4 rounded-full ${health?.model_loaded ? "bg-green-400" : "bg-red-400"}`}></div>
            <span className="text-gray-300">Model: {health?.model_loaded ? "Loaded ✓" : "Not Loaded ✗"}</span>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-gray-300">Device: </span>
            <span className="text-indigo-400 font-mono">{health?.device || "unknown"}</span>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-gray-300">Status: </span>
            <span className={`px-2 py-1 rounded text-xs ${health?.status === "ok" ? "bg-green-500/30 text-green-300" : "bg-red-500/30 text-red-300"}`}>
              {health?.status || "unknown"}
            </span>
          </div>
        </div>
      </div>

      {/* Summary Stats */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="bg-gray-900 rounded-xl p-6 border border-gray-700">
          <p className="text-gray-400 text-sm mb-1">Total Scored</p>
          <p className="text-3xl font-bold text-indigo-400">{topResults.length > 0 ? "165,306+" : "—"}</p>
        </div>
        <div className="bg-gray-900 rounded-xl p-6 border border-gray-700">
          <p className="text-gray-400 text-sm mb-1">Transits</p>
          <p className="text-3xl font-bold text-blue-400">{typeCounts.transit}</p>
        </div>
        <div className="bg-gray-900 rounded-xl p-6 border border-gray-700">
          <p className="text-gray-400 text-sm mb-1">Flares</p>
          <p className="text-3xl font-bold text-orange-400">{typeCounts.flare}</p>
        </div>
        <div className="bg-gray-900 rounded-xl p-6 border border-gray-700">
          <p className="text-gray-400 text-sm mb-1">Eclipses</p>
          <p className="text-3xl font-bold text-purple-400">{typeCounts.eclipse}</p>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="bg-gray-900 rounded-xl p-6 border border-gray-700">
          <p className="text-gray-400 text-sm mb-1">Multi-Flares</p>
          <p className="text-3xl font-bold text-yellow-400">{typeCounts.multi_flare}</p>
        </div>
        <div className="bg-gray-900 rounded-xl p-6 border border-gray-700">
          <p className="text-gray-400 text-sm mb-1">Unknown</p>
          <p className="text-3xl font-bold text-gray-400">{typeCounts.unknown}</p>
        </div>
      </div>

      {/* Top 5 Anomalies */}
      <div className="bg-gray-900 rounded-xl p-6 border border-gray-700">
        <h2 className="text-indigo-400 font-bold text-xl mb-4">Top 5 Anomalies</h2>
        {topResults.length === 0 ? (
          <p className="text-gray-400 text-center py-8">
            No results yet. Run anomaly_scoring_v3.py first or upload a file.
          </p>
        ) : (
          <div className="space-y-3">
            {topResults.map((item, i) => (
              <div key={item.filepath} className="bg-gray-800 rounded-lg p-4 flex items-center gap-4">
                <span className="w-8 text-center text-gray-400 font-bold">#{item.rank}</span>
                <div className="flex-1 min-w-0">
                  <p className="text-gray-100 truncate font-mono text-sm">{item.filepath}</p>
                  <div className="w-full h-2 bg-gray-700 rounded-full mt-1 overflow-hidden">
                    <div
                      className={`h-full ${getScoreBg(item.anomaly_score)} transition-all duration-300`}
                      style={{ width: `${item.anomaly_score * 100}%` }}
                    ></div>
                  </div>
                </div>
                <span className={`${getScoreColor(item.anomaly_score)} font-bold text-lg`}>
                  {item.anomaly_score.toFixed(4)}
                </span>
                {item.classified_type && (
                  <span className={`px-2 py-1 rounded text-xs ${getTypeBadge(item.classified_type)}`}>
                    {item.classified_type}
                  </span>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}