import { useState, useEffect } from "react";
import { getResults, submitFeedback } from "../api";
import LightCurveChart from "./LightCurveChart";

const FEEDBACK_OPTIONS = [
  { value: "interesting", label: "✓ Interesting", color: "bg-green-600 hover:bg-green-500" },
  { value: "not_interesting", label: "✗ Not Interesting", color: "bg-red-600 hover:bg-red-500" },
  { value: "skip", label: "→ Skip", color: "bg-gray-600 hover:bg-gray-500" },
];

export default function ActiveLearning() {
  const [results, setResults] = useState([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [feedback, setFeedback] = useState([]);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [reranked, setReranked] = useState(null);
  const [finished, setFinished] = useState(false);

  const fetchResults = async () => {
    try {
      const data = await getResults(20, 0, 0);
      setResults(data);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchResults();
  }, []);

  const currentItem = results[currentIndex];

  const handleFeedback = (value) => {
    if (!currentItem) return;

    const classifiedType = currentItem.classified_type || "unknown";
    setFeedback(prev => [...prev, {
      filepath: currentItem.filepath,
      feedback: value,
      classified_type: classifiedType
    }]);

    if (currentIndex < results.length - 1) {
      setCurrentIndex(prev => prev + 1);
    } else {
      setFinished(true);
    }
  };

  const handleSubmit = async () => {
    setSubmitting(true);
    try {
      const res = await submitFeedback(feedback);
      setReranked(res);
    } catch (e) {
      console.error(e);
      alert("Failed to submit feedback");
    } finally {
      setSubmitting(false);
    }
  };

  const handleReset = () => {
    setCurrentIndex(0);
    setFeedback([]);
    setReranked(null);
    setFinished(false);
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="animate-spin rounded-full h-12 w-12 border-4 border-indigo-400 border-t-transparent"></div>
      </div>
    );
  }

  if (results.length === 0) {
    return (
      <div className="bg-gray-800 rounded-xl p-8 text-center text-gray-400">
        No results found. Run anomaly_scoring_v3.py first.
      </div>
    );
  }

  // Show reranked results
  if (reranked) {
    return (
      <div className="bg-gray-900 rounded-xl border border-gray-700 p-6 space-y-6 max-w-3xl mx-auto">
        <h2 className="text-2xl font-bold text-indigo-400 text-center">Re-Ranking Complete</h2>
        <p className="text-gray-400 text-center">{reranked.message}</p>

        <div className="bg-gray-800 rounded-lg p-4">
          <h3 className="text-lg font-bold text-indigo-400 mb-3">New Top 5</h3>
          <div className="space-y-2">
            {reranked.new_top_5.map((item, i) => (
              <div key={item.filepath} className="flex items-center justify-between bg-gray-700 rounded p-3">
                <div>
                  <p className="font-mono text-sm text-gray-300">#{item.rank} {item.filepath}</p>
                  <p className="text-xs text-gray-500">Score: {item.anomaly_score.toFixed(4)}</p>
                </div>
                <span className="px-2 py-1 bg-indigo-600 rounded text-xs text-white">New Rank: #{item.rank}</span>
              </div>
            ))}
          </div>
        </div>

        <button
          onClick={handleReset}
          className="w-full py-3 bg-indigo-600 hover:bg-indigo-500 text-white font-bold rounded-lg transition-colors"
        >
          Start Over
        </button>
      </div>
    );
  }

  // Show review interface
  if (!finished && currentItem) {
    return (
      <div className="max-w-4xl mx-auto space-y-6">
        {/* Progress */}
        <div className="bg-gray-900 rounded-xl border border-gray-700 p-4">
          <div className="flex items-center justify-between mb-2">
            <h2 className="text-xl font-bold text-indigo-400">Active Learning Review</h2>
            <span className="text-gray-400">Reviewing {currentIndex + 1} / {results.length}</span>
          </div>
          <div className="w-full h-3 bg-gray-700 rounded-full overflow-hidden">
            <div
              className="h-full bg-indigo-500 transition-all duration-300"
              style={{ width: `${((currentIndex + 1) / results.length) * 100}%` }}
            ></div>
          </div>
        </div>

        {/* Current Item Info */}
        <div className="bg-gray-900 rounded-xl border border-gray-700 p-4">
          <div className="flex items-center gap-4 flex-wrap">
            <span className="px-3 py-1 bg-gray-700 rounded text-sm font-mono text-gray-300">
              Rank #{currentItem.rank}
            </span>
            <span className="px-3 py-1 bg-indigo-600 rounded text-sm font-bold text-white">
              Score: {currentItem.anomaly_score.toFixed(4)}
            </span>
            {currentItem.classified_type && (
              <span className="px-3 py-1 bg-gray-700 rounded text-sm text-gray-300 border border-gray-600">
                Type: {currentItem.classified_type}
              </span>
            )}
            {currentItem.is_planet_candidate && (
              <span className="px-3 py-1 bg-yellow-500/30 text-yellow-300 rounded text-sm border border-yellow-500/30">
                ★ Planet Candidate
              </span>
            )}
          </div>
        </div>

        {/* Light Curve Chart */}
        <LightCurveChart filepath={currentItem.filepath} />

        {/* Feedback Buttons */}
        <div className="bg-gray-900 rounded-xl border border-gray-700 p-6">
          <p className="text-gray-300 mb-4 text-center">Is this anomaly interesting?</p>
          <div className="flex gap-4 justify-center flex-wrap">
            {FEEDBACK_OPTIONS.map(opt => (
              <button
                key={opt.value}
                onClick={() => handleFeedback(opt.value)}
                className={`px-6 py-3 rounded-lg font-bold text-white transition-colors ${opt.color}`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  // Show finish early option
  if (finished && !reranked) {
    return (
      <div className="bg-gray-900 rounded-xl border border-gray-700 p-8 text-center max-w-md mx-auto">
        <h2 className="text-2xl font-bold text-indigo-400 mb-4">Review Complete</h2>
        <p className="text-gray-400 mb-6">
          Reviewed {feedback.length} anomalies. Ready to re-rank?
        </p>
        <div className="flex gap-4 justify-center">
          <button
            onClick={handleSubmit}
            disabled={submitting}
            className="px-8 py-3 bg-indigo-600 hover:bg-indigo-500 text-white font-bold rounded-lg transition-colors disabled:opacity-50"
          >
            {submitting ? "Re-Ranking..." : "Submit & Re-Rank"}
          </button>
          <button
            onClick={handleReset}
            className="px-8 py-3 bg-gray-700 hover:bg-gray-600 text-white font-bold rounded-lg transition-colors"
          >
            Start Over
          </button>
        </div>
      </div>
    );
  }

  return null;
}