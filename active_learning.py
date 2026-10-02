"""
=============================================================
active_learning.py — Interactive Anomaly Re-Ranking
Project: LightAnomaly v2 — Self-Supervised Astronomical Light Curve Anomaly Detection
=============================================================

PURPOSE:
  Allow the user to interactively re-rank anomalies based on what they find interesting.

LOGIC:
  1. Load Results/anomaly_scores.csv
  2. Load Results/classified_anomalies.csv for anomaly types
  3. Show top 20 anomalies one by one (print filepath + score)
  4. For each, ask user: [1] Interesting  [2] Not interesting  [3] Skip
  5. After reviewing 20, compute a re-ranking:
     - "Interesting" items: boost score by +0.3
     - "Not interesting" items: reduce similar-type items by −0.1 (use classified_type)
  6. Save re-ranked list to Results/active_learning_scores.csv
  7. Print new top 20 after re-ranking

RUN:
  python active_learning.py
=============================================================
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
SCORES_CSV          = "Results/anomaly_scores.csv"
CLASSIFIED_CSV      = "Results/classified_anomalies.csv"
OUTPUT_CSV          = "Results/active_learning_scores.csv"
TOP_N_REVIEW        = 20      # number of anomalies to review
INTERESTING_BOOST   = 0.3     # score boost for "interesting"
NOT_INTERESTING_PEN = 0.1     # penalty for similar types to "not interesting"

# ─────────────────────────────────────────


def load_data():
    """Load scores and classifications."""
    if not os.path.exists(SCORES_CSV):
        print(f"[ERROR] {SCORES_CSV} not found. Run anomaly_scoring.py first.")
        return None, None
    
    scores_df = pd.read_csv(SCORES_CSV)
    
    # Load classifications if available
    class_df = None
    if os.path.exists(CLASSIFIED_CSV):
        class_df = pd.read_csv(CLASSIFIED_CSV)
        print(f"  Loaded classifications: {len(class_df)} entries")
    else:
        print(f"  No classification file found at {CLASSIFIED_CSV}")
    
    return scores_df, class_df


def interactive_review(top_df, class_df):
    """Present top anomalies for user review."""
    print(f"\n{'='*70}")
    print(f"  ACTIVE LEARNING — Interactive Re-Ranking")
    print(f"  Review top {TOP_N_REVIEW} anomalies and rate them")
    print(f"  Commands: [1] Interesting  [2] Not interesting  [3] Skip  [q] Quit")
    print(f"{'='*70}\n")
    
    interesting = []
    not_interesting = []
    skipped = []
    
    for idx, row in top_df.head(TOP_N_REVIEW).iterrows():
        rank = row["rank"]
        filepath = row["filepath"]
        score = row["anomaly_score"]
        
        # Get classified type if available
        class_type = "unknown"
        if class_df is not None:
            match = class_df[class_df["filepath"] == filepath]
            if len(match) > 0:
                class_type = match.iloc[0]["classified_type"]
        
        print(f"  Rank #{rank:3d} | Score: {score:.4f} | Type: {class_type:12s} | {filepath}")
        
        while True:
            try:
                choice = input("    [1] Interesting  [2] Not interesting  [3] Skip  [q] Quit  →  ").strip().lower()
                
                if choice in ["1", "interesting", "i"]:
                    interesting.append({"rank": rank, "filepath": filepath, "score": score, "type": class_type})
                    print(f"      → Marked INTERESTING (+{INTERESTING_BOOST} boost)")
                    break
                elif choice in ["2", "not interesting", "not", "n"]:
                    not_interesting.append({"rank": rank, "filepath": filepath, "score": score, "type": class_type})
                    print(f"      → Marked NOT INTERESTING (similar types penalized by -{NOT_INTERESTING_PEN})")
                    break
                elif choice in ["3", "skip", "s"]:
                    skipped.append({"rank": rank, "filepath": filepath, "score": score, "type": class_type})
                    print(f"      → Skipped")
                    break
                elif choice in ["q", "quit"]:
                    print("    Quitting review...")
                    return interesting, not_interesting, skipped
                else:
                    print("    Invalid choice. Please enter 1, 2, 3, or q.")
            except KeyboardInterrupt:
                print("\n    Interrupted. Saving current progress...")
                return interesting, not_interesting, skipped
            except EOFError:
                print("\n    EOF. Saving current progress...")
                return interesting, not_interesting, skipped
        
        print()
    
    return interesting, not_interesting, skipped


def compute_reranked_scores(scores_df, interesting, not_interesting, class_df=None):
    """Compute new scores based on user feedback."""
    # Start with original scores
    new_scores = scores_df.copy()
    new_scores["adjusted_score"] = new_scores["anomaly_score"].copy()

    # Merge classified_type into new_scores if classification data is available
    if class_df is not None:
        type_map = dict(zip(class_df["filepath"], class_df["classified_type"]))
        new_scores["classified_type"] = new_scores["filepath"].map(type_map).fillna("unknown")
    else:
        new_scores["classified_type"] = "unknown"

    # Apply boosts for interesting items
    for item in interesting:
        filepath = item["filepath"]
        mask = new_scores["filepath"] == filepath
        if mask.any():
            new_scores.loc[mask, "adjusted_score"] += INTERESTING_BOOST

    # Apply penalties for all items sharing the same classified_type as
    # "not interesting" items (excluding "unknown" to avoid mass penalisation)
    not_interesting_types = set(item["type"] for item in not_interesting) - {"unknown", "error"}

    for ntype in not_interesting_types:
        mask = new_scores["classified_type"] == ntype
        new_scores.loc[mask, "adjusted_score"] -= NOT_INTERESTING_PEN

    # Ensure scores stay in [0, 1] range
    new_scores["adjusted_score"] = new_scores["adjusted_score"].clip(0, 1)

    # Re-sort by adjusted score
    new_scores = new_scores.sort_values("adjusted_score", ascending=False).reset_index(drop=True)
    new_scores["new_rank"] = range(1, len(new_scores) + 1)

    return new_scores


def print_comparison(original_df, reranked_df, n=20):
    """Print side-by-side comparison of original vs re-ranked top N."""
    print(f"\n{'='*100}")
    print(f"  TOP {n} COMPARISON: Original vs Re-Ranked")
    print(f"{'='*100}")
    print(f"  {'Orig Rank':>9}  {'New Rank':>8}  {'Score':>7}  {'Adj Score':>9}  {'ΔRank':>6}  Filepath")
    print(f"  {'-'*9}  {'-'*8}  {'-'*7}  {'-'*9}  {'-'*6}  {'-'*50}")
    
    for i in range(min(n, len(reranked_df))):
        row = reranked_df.iloc[i]
        filepath = row["filepath"]
        orig_rank = row["rank"]
        new_rank = row["new_rank"]
        orig_score = row["anomaly_score"]
        adj_score = row["adjusted_score"]
        delta = orig_rank - new_rank
        
        delta_str = f"{delta:+d}" if delta != 0 else "  0"
        
        print(f"  {orig_rank:>9}  {new_rank:>8}  {orig_score:>7.4f}  {adj_score:>9.4f}  {delta_str:>6}  {filepath}")
    
    print(f"{'='*100}\n")


def main():
    print(f"\n{'='*60}")
    print(f"  ACTIVE LEARNING — Interactive Anomaly Re-Ranking")
    print(f"{'='*60}")
    print(f"  Scores CSV     : {SCORES_CSV}")
    print(f"  Classified CSV : {CLASSIFIED_CSV}")
    print(f"  Output CSV     : {OUTPUT_CSV}")
    print(f"  Review count   : {TOP_N_REVIEW}")
    print(f"  Boost/Penalty  : +{INTERESTING_BOOST} / -{NOT_INTERESTING_PEN}")
    print(f"{'='*60}\n")
    
    # Load data
    scores_df, class_df = load_data()
    if scores_df is None:
        return
    
    # Interactive review
    interesting, not_interesting, skipped = interactive_review(scores_df, class_df)
    
    print(f"\n  Review complete:")
    print(f"    Interesting      : {len(interesting)}")
    print(f"    Not interesting  : {len(not_interesting)}")
    print(f"    Skipped          : {len(skipped)}")
    
    if len(interesting) == 0 and len(not_interesting) == 0:
        print("  No feedback given. Exiting without changes.")
        return
    
    # Compute re-ranked scores
    print("\n  Computing re-ranked scores...")
    reranked_df = compute_reranked_scores(scores_df, interesting, not_interesting, class_df)
    
    # Print comparison
    print_comparison(scores_df, reranked_df, 20)
    
    # Save results
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    output_cols = ["new_rank", "filepath", "anomaly_score", "adjusted_score", "rank"]
    # Include other columns from original
    extra_cols = [c for c in scores_df.columns if c not in output_cols]
    reranked_df[output_cols + extra_cols].to_csv(OUTPUT_CSV, index=False)
    
    print(f"  Re-ranked scores saved → {OUTPUT_CSV}")
    print(f"\n  New top 5:")
    for i, row in reranked_df.head(5).iterrows():
        print(f"    #{row['new_rank']:3d}  {row['filepath']}  (orig score: {row['anomaly_score']:.4f}, adj: {row['adjusted_score']:.4f})")
    
    print(f"\n{'='*60}")
    print(f"  ACTIVE LEARNING COMPLETE")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()