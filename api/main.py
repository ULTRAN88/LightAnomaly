from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np
import json
import os
import torch

from api.config import SCORES_CSV, EMBEDDINGS_NPY, FILEPATHS_NPY, FIXED_LEN, TOP_K
from api.schemas import ScoreResponse, AnomalyResult, EmbeddingPoint, ActiveLearningFeedback, ReRankResponse
from api.inference import scorer
from api.preprocess import preprocess_file

# classify_residual is imported from existing classify_anomalies.py
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from classify_anomalies import classify_residual


@asynccontextmanager
async def lifespan(app: FastAPI):
    scorer.load()
    yield


app = FastAPI(title="LightAnomaly v3 API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/score", response_model=ScoreResponse)
async def score_endpoint(file: UploadFile = File(...)):
    try:
        flux = preprocess_file(file.filename, await file.read())
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    result = scorer.score_single(flux)

    # Reconstruct to get residual for classification
    with torch.no_grad():
        x = torch.tensor(flux[None, None, :], dtype=torch.float32).to(scorer.device)
        _, x_recon, _ = scorer.model(x)
        residual = np.abs(flux - x_recon.cpu().numpy()[0, 0])

    classified_type, confidence = classify_residual(residual)

    # Estimate rank
    rank_estimate = None
    if scorer.scores_df is not None:
        scores = scorer.scores_df["anomaly_score"].values
        rank_estimate = int((scores > result["anomaly_score"]).sum()) + 1

    return ScoreResponse(
        filepath=file.filename,
        anomaly_score=result["anomaly_score"],
        classified_type=classified_type,
        confidence=confidence,
        recon_error=result["recon_error"],
        rank_estimate=rank_estimate
    )


@app.get("/results", response_model=list[AnomalyResult])
async def get_results(limit: int = 100, offset: int = 0, min_score: float = 0.0):
    if not os.path.exists(SCORES_CSV):
        return []

    df = pd.read_csv(SCORES_CSV)

    # Merge classified types
    classified_csv = os.path.join(os.path.dirname(SCORES_CSV), "classified_anomalies.csv")
    if os.path.exists(classified_csv):
        class_df  = pd.read_csv(classified_csv)
        type_map  = dict(zip(class_df["filepath"], class_df["classified_type"]))
        conf_map  = dict(zip(class_df["filepath"], class_df["confidence"]))
        df["classified_type"] = df["filepath"].map(type_map).fillna("unknown")
        df["confidence"]      = df["filepath"].map(conf_map).fillna(0.0)
    else:
        df["classified_type"] = "unknown"
        df["confidence"]      = 0.0

    # Merge phase fold results
    phase_csv = os.path.join(os.path.dirname(SCORES_CSV), "phase_fold_results.csv")
    if os.path.exists(phase_csv):
        phase_df = pd.read_csv(phase_csv)
        planet_map = dict(zip(phase_df["filepath"], phase_df["is_planet_candidate"]))
        period_map = dict(zip(phase_df["filepath"], phase_df["best_period_days"]))
        df["is_planet_candidate"] = df["filepath"].map(planet_map).fillna(False)
        df["best_period_days"]    = df["filepath"].map(period_map)
    else:
        df["is_planet_candidate"] = False
        df["best_period_days"]    = None

    df = df[df["anomaly_score"] >= min_score]
    df = df.sort_values("anomaly_score", ascending=False)
    df = df.iloc[offset : offset + limit]

    results = []
    for _, row in df.iterrows():
        results.append(AnomalyResult(
            rank=int(row["rank"]),
            filepath=str(row["filepath"]),
            anomaly_score=float(row["anomaly_score"]),
            classified_type=str(row.get("classified_type", "unknown")),
            confidence=float(row.get("confidence", 0.0)),
            is_planet_candidate=bool(row.get("is_planet_candidate", False)),
            best_period_days=float(row["best_period_days"])
                if pd.notna(row.get("best_period_days")) else None
        ))
    return results


@app.get("/embeddings", response_model=list[EmbeddingPoint])
async def get_embeddings():
    if not os.path.exists(EMBEDDINGS_NPY) or not os.path.exists(FILEPATHS_NPY):
        return []

    embeddings = np.load(EMBEDDINGS_NPY)
    filepaths = np.load(FILEPATHS_NPY, allow_pickle=True)

    # Check for cached UMAP
    umap_cache = os.path.join(os.path.dirname(EMBEDDINGS_NPY), "umap_cache_v3.npy")
    if os.path.exists(umap_cache):
        umap_coords = np.load(umap_cache)
    else:
        # Run UMAP
        try:
            import umap
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, metric="euclidean")
            umap_coords = reducer.fit_transform(embeddings)
            np.save(umap_cache, umap_coords)
        except ImportError:
            # Fallback: use first two PCA components
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            umap_coords = pca.fit_transform(embeddings)

    # Load scores and classifications
    scores_dict = {}
    class_dict = {}
    if os.path.exists(SCORES_CSV):
        scores_df = pd.read_csv(SCORES_CSV)
        scores_dict = dict(zip(scores_df["filepath"], scores_df["anomaly_score"]))
    class_csv = os.path.join(os.path.dirname(SCORES_CSV), "classified_anomalies.csv")
    if os.path.exists(class_csv):
        class_df = pd.read_csv(class_csv)
        class_dict = dict(zip(class_df["filepath"], class_df["classified_type"]))

    # Get planet host filenames
    planet_files = set()
    real_planets_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Datasets", "Real_Planets")
    if os.path.exists(real_planets_dir):
        planet_files = set(f for f in os.listdir(real_planets_dir) if f.endswith(".npy"))

    points = []
    for i, fp in enumerate(filepaths):
        points.append(EmbeddingPoint(
            filepath=fp,
            x=float(umap_coords[i, 0]),
            y=float(umap_coords[i, 1]),
            anomaly_score=float(scores_dict.get(fp, 0.0)),
            is_planet=fp in planet_files,
            classified_type=class_dict.get(fp)
        ))
    return points


@app.get("/curve/{filepath:path}")
async def get_curve(filepath: str):
    search_dirs = [
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "Datasets", "Kepler_Processed"),
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "Datasets", "Real_Planets"),
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "Datasets", "Anomalies"),
    ]

    file_path = None
    for d in search_dirs:
        path = os.path.join(d, filepath)
        if os.path.exists(path):
            file_path = path
            break

    if file_path is None:
        raise HTTPException(status_code=404, detail="File not found")

    flux = np.load(file_path)

    # Get reconstruction
    with torch.no_grad():
        x = torch.tensor(flux[None, None, :], dtype=torch.float32).to(scorer.device)
        _, x_recon, _ = scorer.model(x)
        recon = x_recon.cpu().numpy()[0, 0]

    residual = np.abs(flux - recon)

    return {
        "original": flux.tolist(),
        "reconstruction": recon.tolist(),
        "residual": residual.tolist()
    }


@app.post("/active_learning/feedback", response_model=ReRankResponse)
async def active_learning_feedback(feedback_list: list[ActiveLearningFeedback]):
    # Import the re-ranking logic from active_learning.py
    from active_learning import compute_reranked_scores, load_data

    scores_df, class_df = load_data()
    if scores_df is None:
        raise HTTPException(status_code=400, detail="Scores CSV not found")

    # Convert feedback to the format expected by compute_reranked_scores
    interesting = []
    not_interesting = []
    for fb in feedback_list:
        if fb.feedback == "interesting":
            row = scores_df[scores_df["filepath"] == fb.filepath]
            if len(row) > 0:
                interesting.append({"rank": int(row.iloc[0]["rank"]), "filepath": fb.filepath,
                                    "score": float(row.iloc[0]["anomaly_score"]), "type": fb.classified_type or "unknown"})
        elif fb.feedback == "not_interesting":
            row = scores_df[scores_df["filepath"] == fb.filepath]
            if len(row) > 0:
                not_interesting.append({"rank": int(row.iloc[0]["rank"]), "filepath": fb.filepath,
                                        "score": float(row.iloc[0]["anomaly_score"]), "type": fb.classified_type or "unknown"})

    reranked_df = compute_reranked_scores(scores_df, interesting, not_interesting, class_df)

    # Save results
    output_csv = os.path.join(os.path.dirname(SCORES_CSV), "active_learning_scores_v3.csv")
    output_cols = ["new_rank", "filepath", "anomaly_score", "adjusted_score", "rank"]
    extra_cols = [c for c in scores_df.columns if c not in output_cols]
    reranked_df[output_cols + extra_cols].to_csv(output_csv, index=False)

    # Get new top 5
    new_top_5 = []
    for i, row in reranked_df.head(5).iterrows():
        new_top_5.append(AnomalyResult(
            rank=int(row["new_rank"]),
            filepath=row["filepath"],
            anomaly_score=float(row["adjusted_score"]),
            classified_type=row.get("classified_type"),
            confidence=None,
            is_planet_candidate=None,
            best_period_days=None
        ))

    return ReRankResponse(
        message=f"Re-ranked based on {len(interesting)} interesting and {len(not_interesting)} not interesting items",
        new_top_5=new_top_5
    )


@app.websocket("/ws/progress")
async def websocket_progress(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            # Echo back for now - can be extended for real progress streaming
            await websocket.send_text(json.dumps({
                "type": "progress",
                "pct": 0,
                "message": f"Received: {data}"
            }))
    except Exception:
        pass


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": scorer._loaded,
        "device": str(scorer.device)
    }