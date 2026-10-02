import numpy as np
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
import os

from api.config import (MODEL_PATH_V3, FIXED_LEN, LATENT_DIM,
                        EMBEDDINGS_NPY, FILEPATHS_NPY, SCORES_CSV,
                        RECON_WEIGHT, KNN_WEIGHT, KNN_K)
from model_v3 import HybridAnomalyNet


class AnomalyScorer:
    """
    Singleton-style class. Load once at startup, reuse for all requests.
    """
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.knn = None
        self.scaler_recon = MinMaxScaler()
        self.scaler_knn = MinMaxScaler()
        self.all_embeddings = None
        self.all_filepaths = None
        self.scores_df = None
        self._loaded = False

    def load(self):
        """Load model + KNN index from disk. Call once at startup."""
        # Load model
        checkpoint = torch.load(MODEL_PATH_V3, map_location=self.device, weights_only=False)
        self.model = HybridAnomalyNet().to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        # Load pre-computed embeddings if available (for KNN)
        if os.path.exists(EMBEDDINGS_NPY) and os.path.exists(FILEPATHS_NPY):
            self.all_embeddings = np.load(EMBEDDINGS_NPY)
            self.all_filepaths = np.load(FILEPATHS_NPY, allow_pickle=True)
            self.knn = NearestNeighbors(n_neighbors=KNN_K + 1, metric="cosine", n_jobs=-1)
            self.knn.fit(self.all_embeddings)

        # Load scores CSV for rank lookup
        if os.path.exists(SCORES_CSV):
            import pandas as pd
            self.scores_df = pd.read_csv(SCORES_CSV)

        self._loaded = True

    def score_single(self, flux: np.ndarray) -> dict:
        """
        Score a single (4096,) flux array.
        Returns dict with keys: anomaly_score, recon_error, embedding (list).
        If KNN index available, includes knn_score.
        """
        assert flux.shape == (FIXED_LEN,), f"Expected (4096,), got {flux.shape}"
        self.model.eval()
        mse_fn = nn.MSELoss(reduction="none")

        with torch.no_grad():
            x = torch.tensor(flux[None, None, :], dtype=torch.float32).to(self.device)
            z, x_recon, _ = self.model(x)
            recon_error = mse_fn(x_recon, x).mean().item()
            embedding = z.cpu().numpy()[0]

        result = {
            "recon_error": recon_error,
            "embedding": embedding.tolist()
        }

        if self.knn is not None:
            dists, _ = self.knn.kneighbors(embedding[None, :])
            knn_score = float(dists[0, 1:].mean())  # exclude self (index 0)
            result["knn_score"] = knn_score
        else:
            result["knn_score"] = recon_error  # fallback

        # Combine: normalize both scores to [0,1] relative to known distribution
        # Use simple sigmoid-based normalization when scaler not fitted
        result["anomaly_score"] = min(1.0, 0.8 * recon_error * 100 + 0.2 * result["knn_score"])
        return result


# Module-level singleton — imported by main.py
scorer = AnomalyScorer()