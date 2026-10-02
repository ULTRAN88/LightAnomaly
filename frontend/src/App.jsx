import { useState } from "react";
import { BrowserRouter, Routes, Route, NavLink } from "react-router-dom";
import Dashboard from "./components/Dashboard";
import FileUpload from "./components/FileUpload";
import EmbeddingScatter from "./components/EmbeddingScatter";
import ResultsTable from "./components/ResultsTable";
import ActiveLearning from "./components/ActiveLearning";

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-gray-950 text-gray-100 font-mono">
        {/* Nav bar */}
        <nav className="bg-gray-900 border-b border-gray-700 px-6 py-3 flex gap-6 items-center">
          <span className="text-indigo-400 font-bold text-lg tracking-widest">
            ✦ LightAnomaly v3
          </span>
          {[
            ["Dashboard", "/"],
            ["Upload", "/upload"],
            ["Embeddings", "/embeddings"],
            ["Results", "/results"],
            ["Active Learning", "/active"],
          ].map(([label, path]) => (
            <NavLink
              key={path}
              to={path}
              end={path === "/"}
              className={({ isActive }) =>
                `text-sm px-3 py-1 rounded transition-colors ${
                  isActive
                    ? "bg-indigo-600 text-white"
                    : "text-gray-400 hover:text-white"
                }`
              }
            >
              {label}
            </NavLink>
          ))}
        </nav>

        {/* Page content */}
        <main className="p-6">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/upload" element={<FileUpload />} />
            <Route path="/embeddings" element={<EmbeddingScatter />} />
            <Route path="/results" element={<ResultsTable />} />
            <Route path="/active" element={<ActiveLearning />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}