import { useState, useEffect } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { getCurve } from "../api";

const DOWNSAMPLE_FACTOR = 4; // 4096 -> 1024 points

function downsample(arr, factor = DOWNSAMPLE_FACTOR) {
  const result = [];
  for (let i = 0; i < arr.length; i += factor) {
    result.push(arr[i]);
  }
  return result;
}

export default function LightCurveChart({ filepath, data }) {
  const [chartData, setChartData] = useState(data || null);
  const [loading, setLoading] = useState(!data);

  useEffect(() => {
    if (filepath && !data) {
      const fetchCurve = async () => {
        try {
          const res = await getCurve(filepath);
          setChartData(res);
        } catch (e) {
          console.error("Failed to fetch curve:", e);
        } finally {
          setLoading(false);
        }
      };
      fetchCurve();
    } else if (data) {
      setLoading(false);
    }
  }, [filepath, data]);

  if (loading) {
    return (
      <div className="bg-gray-800 rounded-xl p-8 text-center">
        <div className="animate-spin rounded-full h-10 w-10 border-4 border-indigo-400 border-t-transparent mx-auto mb-3"></div>
        <p className="text-gray-400">Loading light curve...</p>
      </div>
    );
  }

  if (!chartData) {
    return (
      <div className="bg-gray-800 rounded-xl p-8 text-center text-red-400">
        Failed to load light curve data
      </div>
    );
  }

  const original = downsample(chartData.original);
  const reconstruction = downsample(chartData.reconstruction);
  const residual = downsample(chartData.residual);

  const chartProps = {
    width: "100%",
    height: 120,
    margin: { top: 10, right: 10, bottom: 0, left: 40 },
  };

  const lineProps = {
    type: "monotone",
    dot: false,
    strokeWidth: 1.5,
    activeDot: { r: 4 },
  };

  const tooltipContent = ({ active, payload }) => {
    if (active && payload && payload.length) {
      return (
        <div className="bg-gray-900 border border-gray-600 rounded p-2 text-xs">
          <p className="text-indigo-400">Timestep: {payload[0].payload?.x || payload[0].name}</p>
          {payload.map((entry, i) => (
            <p key={i} className={entry.color === "#60a5fa" ? "text-blue-400" : entry.color === "#fb923c" ? "text-orange-400" : "text-red-400"}>
              {entry.name}: {entry.value?.toFixed(4)}
            </p>
          ))}
        </div>
      );
    }
    return null;
  };

  return (
    <div className="bg-gray-800 rounded-xl p-4 space-y-6">
      <h3 className="text-indigo-400 font-bold text-lg">Light Curve Analysis</h3>

      {/* Panel 1: Original */}
      <div className="bg-gray-900 rounded-lg p-3">
        <p className="text-blue-400 text-sm font-mono mb-2">Original Light Curve</p>
        <ResponsiveContainer {...chartProps}>
          <LineChart data={original.map((v, i) => ({ timestep: i * DOWNSAMPLE_FACTOR, value: v }))}>
            <CartesianGrid strokeDasharray="3 3" stroke="#374151" vertical={false} />
            <XAxis
              type="number"
              dataKey="timestep"
              tick={{ fill: "#6b7280", fontSize: 10 }}
              axisLine={{ stroke: "#374151" }}
              tickLine={false}
              hide={true}
            />
            <YAxis
              tick={{ fill: "#6b7280", fontSize: 10 }}
              axisLine={{ stroke: "#374151" }}
              tickLine={false}
              width={40}
            />
            <Tooltip content={tooltipContent} />
            <Line
              {...lineProps}
              dataKey="value"
              stroke="#60a5fa"
              name="Original"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Panel 2: Reconstruction */}
      <div className="bg-gray-900 rounded-lg p-3">
        <p className="text-orange-400 text-sm font-mono mb-2">Model Reconstruction</p>
        <ResponsiveContainer {...chartProps}>
          <LineChart data={original.map((v, i) => ({
            timestep: i * DOWNSAMPLE_FACTOR,
            original: v,
            reconstruction: reconstruction[i],
          }))}>
            <CartesianGrid strokeDasharray="3 3" stroke="#374151" vertical={false} />
            <XAxis
              type="number"
              dataKey="timestep"
              tick={{ fill: "#6b7280", fontSize: 10 }}
              axisLine={{ stroke: "#374151" }}
              tickLine={false}
              hide={true}
            />
            <YAxis
              tick={{ fill: "#6b7280", fontSize: 10 }}
              axisLine={{ stroke: "#374151" }}
              tickLine={false}
              width={40}
            />
            <Tooltip content={tooltipContent} />
            <Line
              {...lineProps}
              dataKey="original"
              stroke="#60a5fa"
              strokeOpacity={0.5}
              name="Original"
            />
            <Line
              {...lineProps}
              dataKey="reconstruction"
              stroke="#fb923c"
              name="Reconstruction"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Panel 3: Residual */}
      <div className="bg-gray-900 rounded-lg p-3">
        <p className="text-red-400 text-sm font-mono mb-2">Residual |Original − Reconstruction|</p>
        <ResponsiveContainer {...chartProps}>
          <LineChart data={residual.map((v, i) => ({ timestep: i * DOWNSAMPLE_FACTOR, value: v }))}>
            <CartesianGrid strokeDasharray="3 3" stroke="#374151" vertical={false} />
            <XAxis
              type="number"
              dataKey="timestep"
              tick={{ fill: "#6b7280", fontSize: 10 }}
              axisLine={{ stroke: "#374151" }}
              tickLine={false}
            />
            <YAxis
              tick={{ fill: "#6b7280", fontSize: 10 }}
              axisLine={{ stroke: "#374151" }}
              tickLine={false}
              width={40}
            />
            <Tooltip content={tooltipContent} />
            <Line
              {...lineProps}
              dataKey="value"
              stroke="#f87171"
              name="Residual"
            />
          </LineChart>
        </ResponsiveContainer>
        <p className="text-gray-500 text-xs text-center mt-2">Timestep (0–4095)</p>
      </div>
    </div>
  );
}