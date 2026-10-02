import axios from "axios";

const BASE = "http://localhost:8000";

export const scoreFile = async (file) => {
  const form = new FormData();
  form.append("file", file);
  const res = await axios.post(`${BASE}/score`, form, {
    headers: { "Content-Type": "multipart/form-data" }
  });
  return res.data;
};

export const getResults = async (limit = 100, offset = 0, minScore = 0) => {
  const res = await axios.get(`${BASE}/results`, {
    params: { limit, offset, min_score: minScore }
  });
  return res.data;
};

export const getEmbeddings = async () => {
  const res = await axios.get(`${BASE}/embeddings`);
  return res.data;
};

export const getCurve = async (filepath) => {
  const res = await axios.get(`${BASE}/curve/${encodeURIComponent(filepath)}`);
  return res.data;
};

export const submitFeedback = async (feedbackList) => {
  const res = await axios.post(`${BASE}/active_learning/feedback`, feedbackList);
  return res.data;
};

export const getHealth = async () => {
  const res = await axios.get(`${BASE}/health`);
  return res.data;
};