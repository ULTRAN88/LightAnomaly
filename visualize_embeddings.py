"""
=============================================================
visualize_embeddings.py — UMAP 2D Visualization of Embedding Space
Project: LightAnomaly v2 — Self-Supervised Astronomical Light Curve Anomaly Detection
=============================================================

PURPOSE:
  Generate a UMAP 2D visualization of the learned embedding space.

LOGIC:
  1. Load Results/all_embeddings.npy (shape: N × 128)
  2. Load Results/anomaly_scores.csv for anomaly scores
  3. Run UMAP: umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
  4. Create scatter plot:
     - Color points by anomaly score (colormap: plasma)
     - Size: 1.0 for normal, 5.0 for top-1000 anomalies
     - Add colorbar labeled "Anomaly Score"
     - Mark confirmed planet hosts (from Real_Planets/ filenames) as gold stars ★
  5. Save to Results/umap_embedding.png at 300 DPI
  6. Also save an interactive HTML version using plotly if available (skip if not installed)

RUN:
  python visualize_embeddings.py
=============================================================
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Optional: plotly for interactive HTML
try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("[WARNING] umap-learn not installed. Run: pip install umap-learn")
    print("  Skipping UMAP visualization.")

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
EMBEDDINGS_PATH = "Results/all_embeddings_v3.npy"
FILEPATHS_PATH  = "Results/all_filepaths_v3.npy"
SCORES_CSV      = "Results/anomaly_scores_v3.csv"
REAL_PLANETS_DIR = "Datasets/Real_Planets"
OUTPUT_PNG      = "Results/umap_embedding.png"
OUTPUT_HTML     = "Results/umap_embedding.html"

UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST    = 0.1
UMAP_N_COMPONENTS = 2
UMAP_RANDOM_STATE = 42

# Plot settings
TOP_K_MARKER_SIZE = 5.0      # size for top 1000 anomalies
NORMAL_MARKER_SIZE = 1.0     # size for normal stars
COLORMAP = "plasma"
DPI = 300
# ─────────────────────────────────────────


def load_data():
    """Load embeddings, filepaths, and scores."""
    if not os.path.exists(EMBEDDINGS_PATH):
        print(f"[ERROR] {EMBEDDINGS_PATH} not found. Run anomaly_scoring.py first.")
        return None, None, None
    
    if not os.path.exists(SCORES_CSV):
        print(f"[ERROR] {SCORES_CSV} not found. Run anomaly_scoring.py first.")
        return None, None, None
    
    embeddings = np.load(EMBEDDINGS_PATH)
    filepaths = np.load(FILEPATHS_PATH, allow_pickle=True)
    scores_df = pd.read_csv(SCORES_CSV)
    
    # Create anomaly_score array aligned with embeddings order
    # scores_df is sorted by rank, we need to map back to original order
    score_dict = dict(zip(scores_df["filepath"], scores_df["anomaly_score"]))
    anomaly_scores = np.array([score_dict.get(fp, 0.0) for fp in filepaths])
    
    print(f"  Loaded embeddings: {embeddings.shape}")
    print(f"  Loaded filepaths:  {len(filepaths)}")
    print(f"  Loaded scores:     {len(scores_df)}")
    
    return embeddings, filepaths, anomaly_scores


def get_planet_host_filenames():
    """Get set of confirmed planet host filenames from Real_Planets directory."""
    if not os.path.exists(REAL_PLANETS_DIR):
        return set()
    
    planet_files = set(f for f in os.listdir(REAL_PLANETS_DIR) if f.endswith(".npy"))
    return planet_files


def run_umap(embeddings):
    """Run UMAP dimensionality reduction."""
    print(f"  Running UMAP (n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST})...")
    reducer = umap.UMAP(
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        n_components=UMAP_N_COMPONENTS,
        random_state=UMAP_RANDOM_STATE,
        metric="euclidean"
    )
    embedding_2d = reducer.fit_transform(embeddings)
    print(f"  UMAP complete. Output shape: {embedding_2d.shape}")
    return embedding_2d


def create_matplotlib_plot(embedding_2d, anomaly_scores, filepaths, planet_files):
    """Create static matplotlib plot."""
    n = len(embedding_2d)
    
    # Determine marker sizes
    # Top 1000 by anomaly score get larger markers
    top_1000_indices = np.argsort(anomaly_scores)[::-1][:1000]
    sizes = np.full(n, NORMAL_MARKER_SIZE)
    sizes[top_1000_indices] = TOP_K_MARKER_SIZE
    
    # Determine which are planet hosts
    is_planet = np.array([fp in planet_files for fp in filepaths], dtype=bool)
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 12))
    
    # Plot normal stars first (background)
    normal_mask = ~is_planet
    scatter = ax.scatter(
        embedding_2d[normal_mask, 0],
        embedding_2d[normal_mask, 1],
        c=anomaly_scores[normal_mask],
        cmap=COLORMAP,
        s=sizes[normal_mask],
        alpha=0.6,
        edgecolors="none",
        rasterized=True,
        label="Stars"
    )
    
    # Plot planet hosts on top (gold stars)
    if is_planet.any():
        ax.scatter(
            embedding_2d[is_planet, 0],
            embedding_2d[is_planet, 1],
            c="gold",
            s=150,
            marker="*",
            edgecolors="black",
            linewidths=0.5,
            alpha=1.0,
            zorder=10,
            label=f"Confirmed Planets ({is_planet.sum()})"
        )
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, aspect=30)
    cbar.set_label("Anomaly Score", fontsize=12, fontweight="bold")
    cbar.ax.tick_params(labelsize=10)
    
    # Labels and title
    ax.set_xlabel("UMAP Dimension 1", fontsize=13)
    ax.set_ylabel("UMAP Dimension 2", fontsize=13)
    ax.set_title(
        "LightAnomaly v2 — UMAP Embedding Space\n"
        f"Colored by anomaly score (plasma) | Gold ★ = {is_planet.sum()} confirmed planet hosts",
        fontsize=14, fontweight="bold", pad=20
    )
    
    # Legend
    ax.legend(loc="upper right", fontsize=11, framealpha=0.9)
    
    # Grid
    ax.grid(True, alpha=0.2, linestyle="--")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Static plot saved → {OUTPUT_PNG}")


def create_plotly_plot(embedding_2d, anomaly_scores, filepaths, planet_files):
    """Create interactive plotly HTML plot."""
    if not PLOTLY_AVAILABLE:
        return
    
    n = len(embedding_2d)
    
    # Determine marker sizes
    top_1000_indices = np.argsort(anomaly_scores)[::-1][:1000]
    sizes = np.full(n, NORMAL_MARKER_SIZE)
    sizes[top_1000_indices] = TOP_K_MARKER_SIZE * 3  # scale for plotly
    
    is_planet = np.array([fp in planet_files for fp in filepaths], dtype=bool)
    
    # Create DataFrame for plotly
    df = pd.DataFrame({
        "UMAP_1": embedding_2d[:, 0],
        "UMAP_2": embedding_2d[:, 1],
        "Anomaly_Score": anomaly_scores,
        "Filepath": filepaths,
        "Is_Planet": is_planet,
        "Size": sizes,
        "Type": np.where(is_planet, "Confirmed Planet", "Star")
    })
    
    # Separate planet and non-planet
    df_planets = df[df["Is_Planet"]]
    df_stars = df[~df["Is_Planet"]]
    
    fig = go.Figure()
    
    # Normal stars
    fig.add_trace(go.Scattergl(
        x=df_stars["UMAP_1"],
        y=df_stars["UMAP_2"],
        mode="markers",
        marker=dict(
            size=df_stars["Size"],
            color=df_stars["Anomaly_Score"],
            colorscale=COLORMAP,
            showscale=True,
            colorbar=dict(title="Anomaly Score", thickness=15, len=0.75),
            opacity=0.6,
            line=dict(width=0)
        ),
        text=df_stars["Filepath"],
        hovertemplate="<b>%{text}</b><br>Score: %{marker.color:.4f}<extra></extra>",
        name="Stars"
    ))
    
    # Planet hosts
    if len(df_planets) > 0:
        fig.add_trace(go.Scattergl(
            x=df_planets["UMAP_1"],
            y=df_planets["UMAP_2"],
            mode="markers",
            marker=dict(
                size=15,
                color="gold",
                symbol="star",
                line=dict(width=1, color="black"),
                opacity=1.0
            ),
            text=df_planets["Filepath"],
            hovertemplate="<b>%{text}</b><br>★ CONFIRMED PLANET<extra></extra>",
            name=f"Confirmed Planets ({len(df_planets)})"
        ))
    
    fig.update_layout(
        title=dict(
            text="LightAnomaly v2 — UMAP Embedding Space (Interactive)",
            font=dict(size=16),
            x=0.5
        ),
        xaxis_title="UMAP Dimension 1",
        yaxis_title="UMAP Dimension 2",
        width=1000,
        height=900,
        template="plotly_white",
        legend=dict(x=0.98, y=0.98, xanchor="right", yanchor="top")
    )
    
    fig.write_html(OUTPUT_HTML)
    print(f"  Interactive plot saved → {OUTPUT_HTML}")


def main():
    print(f"\n{'='*60}")
    print(f"  VISUALIZE EMBEDDINGS — UMAP 2D Projection")
    print(f"{'='*60}")
    print(f"  Embeddings: {EMBEDDINGS_PATH}")
    print(f"  Scores:     {SCORES_CSV}")
    print(f"  Planets:    {REAL_PLANETS_DIR}")
    print(f"  Output PNG: {OUTPUT_PNG}")
    if PLOTLY_AVAILABLE:
        print(f"  Output HTML: {OUTPUT_HTML}")
    print(f"{'='*60}\n")
    
    if not UMAP_AVAILABLE:
        print("[ERROR] umap-learn not available. Install with: pip install umap-learn")
        return
    
    # Load data
    embeddings, filepaths, anomaly_scores = load_data()
    if embeddings is None:
        return
    
    # Get planet host filenames
    planet_files = get_planet_host_filenames()
    print(f"  Confirmed planet hosts in Real_Planets/: {len(planet_files)}")
    
    # Run UMAP
    embedding_2d = run_umap(embeddings)
    
    # Create plots
    print("\n  Creating matplotlib plot...")
    create_matplotlib_plot(embedding_2d, anomaly_scores, filepaths, planet_files)
    
    if PLOTLY_AVAILABLE:
        print("  Creating interactive plotly plot...")
        create_plotly_plot(embedding_2d, anomaly_scores, filepaths, planet_files)
    
    print(f"\n{'='*60}")
    print(f"  VISUALIZATION COMPLETE")
    print(f"{'='*60}")
    print(f"  Static plot  → {OUTPUT_PNG}")
    if PLOTLY_AVAILABLE:
        print(f"  Interactive  → {OUTPUT_HTML}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()