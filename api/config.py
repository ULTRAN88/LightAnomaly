import os

BASE_DIR          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR     = os.path.join(BASE_DIR, "Datasets", "Kepler_Processed")
REAL_PLANETS_DIR  = os.path.join(BASE_DIR, "Datasets", "Real_Planets")
ANOMALY_DIR       = os.path.join(BASE_DIR, "Datasets", "Anomalies")
MODEL_PATH_V2     = os.path.join(BASE_DIR, "Models", "best_model.pt")
MODEL_PATH_V3     = os.path.join(BASE_DIR, "Models", "best_model_v3.pt")
RESULTS_DIR       = os.path.join(BASE_DIR, "Results")
SCORES_CSV        = os.path.join(RESULTS_DIR, "anomaly_scores_v3.csv")
EMBEDDINGS_NPY    = os.path.join(RESULTS_DIR, "all_embeddings_v3.npy")
UMAP_CACHE_NPY    = os.path.join(RESULTS_DIR, "umap_cache_v3.npy")
FILEPATHS_NPY     = os.path.join(RESULTS_DIR, "all_filepaths_v3.npy")
FIXED_LEN         = 4096
LATENT_DIM        = 128
TOP_K             = 100
RECON_WEIGHT      = 0.8
KNN_WEIGHT        = 0.2
KNN_K             = 10