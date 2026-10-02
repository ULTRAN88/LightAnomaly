# Self-Supervised Anomaly Ranking of Kepler Stellar Light Curves

> A self-supervised deep learning framework for ranking unusual Kepler stellar light curves using temporal representation learning, reconstruction error, latent-space similarity, and downstream periodicity analysis.

---

## Overview

Astronomical surveys produce extremely large collections of stellar light curves, making manual inspection impractical. Many scientifically interesting observations may appear as rare or unusual temporal patterns, but obtaining reliable anomaly labels for large astronomical datasets is difficult.

This project investigates a **self-supervised anomaly-ranking framework** for Kepler stellar light curves. Instead of requiring manually annotated anomaly labels during representation learning, the model learns compact temporal representations from light-curve data and uses these representations to rank observations according to their degree of unusualness.

The framework combines:

- Temporal deep representation learning
- Convolutional neural networks (CNN)
- Bidirectional LSTM (BiLSTM)
- Transformer encoder
- Reconstruction-based anomaly scoring
- Contrastive representation learning
- Latent-space KNN scoring
- Lomb–Scargle period analysis
- Phase-folding based downstream verification
- Classical and machine-learning baselines

The objective is **anomaly ranking**, not autonomous confirmation of exoplanets.

---

## Research Question

> **Can a self-supervised temporal representation model reliably rank unusual Kepler stellar light curves without requiring manually annotated anomaly labels, and can downstream periodicity analysis help identify candidates with transit-like temporal structure?**

---

## Key Objectives

1. Develop a self-supervised representation-learning pipeline for stellar light curves.
2. Learn meaningful temporal representations without relying on manually assigned anomaly classes during representation learning.
3. Combine reconstruction-based and latent-space anomaly scores.
4. Evaluate the learned representation against classical anomaly-detection baselines.
5. Introduce controlled synthetic anomalies for quantitative evaluation.
6. Investigate whether periodicity analysis can provide additional evidence for transit-like candidates.
7. Provide a reproducible research pipeline for large-scale Kepler light-curve analysis.

---

## Methodology

The overall pipeline is:

```text
Kepler Light Curves
        │
        ▼
Quality Filtering
        │
        ▼
Missing-Value Handling
        │
        ▼
Time Sorting & Normalization
        │
        ▼
Resampling to 4096 Samples
        │
        ▼
┌───────────────────────────────────┐
│ Self-Supervised Temporal Encoder  │
│                                   │
│ CNN → BiLSTM → Transformer        │
└───────────────────────────────────┘
        │
        ├───────────────┐
        ▼               ▼
 Reconstruction      Latent
     Error          Representation
        │               │
        │               ▼
        │          KNN Distance
        │               │
        └───────┬───────┘
                ▼
        Combined Anomaly Score
                │
                ▼
        Candidate Ranking
                │
                ▼
      Periodicity Analysis
                │
        ┌───────┴────────┐
        ▼                ▼
  Lomb–Scargle       Phase Folding
        │                │
        └───────┬────────┘
                ▼
      Transit-like Candidate
             Verification
```

---

## Model Architecture

The representation-learning model uses a hybrid temporal architecture.

### 1. CNN

The convolutional layers learn local temporal patterns such as:

- short-duration flux variations
- localized peaks and dips
- transient events
- morphological structures

### 2. Bidirectional LSTM

The BiLSTM captures longer temporal dependencies in both forward and backward directions.

### 3. Transformer Encoder

Self-attention is used to model relationships between distant regions of the light curve.

### 4. Decoder

The decoder reconstructs the input light curve from the learned latent representation.

### 5. Contrastive Projection Head

A projection head maps latent representations into a lower-dimensional space for contrastive learning.

Current representation dimensions:

```text
Input length        : 4096
Latent dimension    : 128
Projection dimension: 64
KNN neighbors       : 10
```

---

## Self-Supervised Learning

The training objective combines reconstruction and contrastive learning.

Conceptually:

```text
Total Loss =
    0.7 × Reconstruction Loss
  + 0.3 × Contrastive Loss
```

The contrastive objective encourages representations of related light-curve views to remain close while separating unrelated representations.

The reconstruction objective encourages the latent representation to preserve the temporal structure needed to reconstruct the original signal.

---

## Anomaly Scoring

The framework combines two complementary signals.

### Reconstruction Score

Observations that are difficult for the trained model to reconstruct receive a higher anomaly score.

### Latent-Space KNN Score

The distance between a light curve and its nearest neighbors in latent space provides a second measure of unusualness.

The combined ranking score is based on normalized reconstruction and KNN scores:

```text
Anomaly Score =
    0.8 × Reconstruction Score
  + 0.2 × KNN Score
```

Higher scores indicate observations that are more unusual according to the learned representation.

---

## Synthetic Anomalies

To enable quantitative evaluation without relying exclusively on manually labeled astronomical anomalies, controlled synthetic anomaly classes are introduced.

Five anomaly categories are used:

| Class | Description |
|---|---|
| Micro-transit | Small transit-like flux dips |
| Hot-Jupiter transit | Large periodic transit signatures |
| Stellar flare | Short-duration positive flux events |
| Eclipsing binary | Deep periodic eclipses |
| Multi-flare burst | Multiple flare events within a light curve |

The host-free evaluation population contains:

```text
Normal light curves       : 165,306
Synthetic anomalies       : 25,000
Total evaluation curves   : 190,306
```

Each synthetic anomaly category contains:

```text
5,000 observations
```

The current evaluation is intentionally **host-free** and does not include confirmed planet-host observations.

---

## Evaluation

The framework is evaluated using both ranking and classification-oriented metrics.

### Ranking Metrics

- ROC-AUC
- Average Precision (AP)
- Precision@K
- Recall@K
- F1@K
- Lift

### Distribution Metric

- Cohen's d

### Additional Analysis

- Score distributions
- Latent-space visualization
- Recovery by anomaly type
- Periodicity analysis
- Phase-folded candidate inspection

---

## Baselines

The proposed representation-learning pipeline is compared against several baseline approaches, including:

- Statistical anomaly scoring
- Isolation Forest
- K-Nearest Neighbors
- CNN-based representations
- CNN + BiLSTM representations
- CNN + Transformer representations
- Autoencoder-based scoring
- Full hybrid self-supervised pipeline

This enables comparison between classical anomaly detection, learned representations, and the complete hybrid framework.

---

## Periodicity Analysis

Anomaly detection and exoplanet discovery are treated as separate stages.

After anomaly ranking, high-ranked candidates can be investigated using:

### Lomb–Scargle Periodogram

Used to identify periodic structure in unevenly sampled astronomical observations.

### Phase Folding

A candidate light curve can be folded using an estimated period to determine whether repeated transit-like structures align in phase.

Conceptually:

```text
Anomaly Ranking
      │
      ▼
High-Ranked Candidates
      │
      ▼
Period Search
      │
      ▼
Candidate Period
      │
      ▼
Phase Folding
      │
      ▼
Transit-like Structure
```

These downstream analyses are intended as **candidate verification tools** rather than a claim of autonomous exoplanet confirmation.

---

## Dataset

The project uses Kepler stellar light-curve observations.

The original astronomical observations are **not included in this repository** because of their size.

Users should obtain the required data from the appropriate astronomical archives and place the processed files in the local dataset directories expected by the project.

### Recommended local structure

```text
project/
│
├── data/
│   ├── normal/
│   ├── synthetic/
│   └── processed/
│
├── Models/
│
├── Results/
│
├── scripts/
│
├── src/
│
├── notebooks/
│
├── requirements.txt
│
├── .gitignore
│
└── README.md
```

The dataset directories are intentionally excluded from Git.

---

## Repository Structure

A typical project structure is:

```text
.
├── src/
│   ├── preprocessing/
│   ├── models/
│   ├── scoring/
│   ├── evaluation/
│   └── analysis/
│
├── scripts/
│   ├── training/
│   ├── evaluation/
│   └── preprocessing/
│
├── notebooks/
│
├── configs/
│
├── requirements.txt
├── README.md
└── .gitignore
```

Large files such as datasets, trained checkpoints, generated results, and experiment artifacts should remain outside version control unless specifically required.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Create a virtual environment

Using Python:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Data Preparation

Place the downloaded and processed light curves in the directories expected by the preprocessing scripts.

The raw dataset is deliberately excluded from this repository.

Before running the training or evaluation pipeline, verify:

```text
✓ Required light curves are present
✓ Files use the expected format
✓ Input sequences can be resampled to 4096 points
✓ No dataset directory is tracked by Git
```

---

## Training

The training configuration currently uses approximately:

```text
Input length          : 4096
Latent dimension      : 128
Projection dimension  : 64
Optimizer             : AdamW
Learning rate         : 1e-4
Maximum epochs        : 30
Warm-up epochs        : 5
Reconstruction weight : 0.7
Contrastive weight    : 0.3
Temperature           : 0.07
KNN k                 : 10
```

The effective batch size is increased through gradient accumulation.

Run the training script provided in the repository, for example:

```bash
python <training_script>.py
```

> Replace `<training_script>.py` with the actual training entry point in this repository.

---

## Evaluation

For reproducible evaluation, use the canonical evaluation script included in the repository.

Example:

```bash
python evaluate_host_free_all_in_one.py
```

The evaluation pipeline is designed to:

- enforce the intended host-free evaluation population
- use the same evaluation set across methods
- calculate ROC and precision-recall metrics directly
- evaluate ranking performance
- calculate recovery by anomaly type
- generate visualizations
- produce a consolidated evaluation report

---

## Reproducibility

To reproduce an experiment, record:

```text
Python version
PyTorch version
CUDA version
Random seed
Dataset version
Model checkpoint
Training configuration
Evaluation configuration
```

For research comparisons, the exact dataset split and checkpoint should be preserved.

---

## Results

The project evaluates anomaly ranking using both global and top-K metrics.

The most important reported metrics include:

```text
ROC-AUC
Average Precision
Precision@100
Precision@1000
Recall@K
F1@K
Lift
Cohen's d
```

Results should be generated from the canonical evaluation pipeline rather than mixing outputs from different experiment runs.

> **Note:** Generated experiment results are intentionally not committed to the repository by default. This avoids versioning large or stale experiment artifacts and keeps the repository focused on reproducible source code.

---

## Visual Analysis

The project can generate several diagnostic visualizations:

### ROC Curve

Compares the true-positive rate and false-positive rate across thresholds.

### Precision-Recall Curve

Useful for evaluating anomaly detection under class imbalance.

### Score Distribution

Shows the separation between normal and anomalous observations.

### Latent-Space Visualization

Projects learned representations into two dimensions for visual inspection of structure and anomaly separation.

### Light-Curve Examples

Visualizes representative observations from the highest-ranked candidates.

### Periodicity Analysis

Examines periodic signals using Lomb–Scargle and phase folding where valid time-series information is available.

---

## Research Scope

This project focuses on:

- anomaly ranking
- self-supervised temporal representation learning
- rare-event discovery
- large-scale Kepler light-curve analysis
- downstream periodicity analysis

It does **not** claim that anomaly scores alone are sufficient to confirm an exoplanet.

A high anomaly score only indicates that an observation is unusual according to the learned model.

Astronomical validation requires additional analysis and, ultimately, scientific confirmation.

---

## Limitations

Current limitations include:

1. Synthetic anomalies do not perfectly represent the diversity of naturally occurring astronomical events.
2. Anomaly-ranking performance depends on the quality and distribution of the underlying light curves.
3. Self-supervised representations may learn survey-specific or preprocessing-specific characteristics.
4. Ranking performance does not directly imply scientific significance.
5. Periodicity alone is insufficient to establish that a signal is caused by a planetary transit.
6. The framework currently focuses on Kepler light curves and may require adaptation for other surveys.

---

## Research Contributions

The project explores a combination of:

- self-supervised temporal representation learning
- CNN + BiLSTM + Transformer architecture
- reconstruction-based anomaly detection
- latent-space KNN scoring
- contrastive representation learning
- controlled synthetic anomaly evaluation
- large-scale anomaly ranking
- downstream periodicity-based candidate verification

The main emphasis is on studying whether learned temporal representations can support scalable astronomical anomaly ranking.

---

## References

Key resources and related research include:

- NASA Kepler Mission
- Mikulski Archive for Space Telescopes (MAST)
- NASA Exoplanet Archive
- Research on CNN-based exoplanet transit detection
- Self-supervised contrastive learning for time-series anomaly detection
- Large-scale astronomical anomaly discovery
- Astronomical light-curve representation learning
- Lomb–Scargle period analysis

---

## Acknowledgements

This project uses astronomical observations and resources made available through NASA and associated scientific data archives.

---

## Status

**Research / Experimental**

The repository contains the implementation and experimentation framework for the project. Results may evolve as experiments are reproduced, validated, and refined.
