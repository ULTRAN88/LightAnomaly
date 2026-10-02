"""
=============================================================
train_v3.py — Training HybridAnomalyNet (LightAnomaly v3)
Project: LightAnomaly v3 — Self-Supervised Astronomical Light Curve Anomaly Detection
=============================================================
RTX 4050 6GB VRAM — optimised for 3-4 hour total training time
=============================================================
"""

import os
import gc
import time
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from model_v3 import HybridAnomalyNet, combined_loss, mse_loss, infonce_loss

# ─────────────────────────────────────────
# CONFIGURATION  (RTX 4050 6 GB / i7-14 core)
# ─────────────────────────────────────────
PROCESSED_DIR      = "Datasets/Kepler_Processed"
REAL_PLANETS_DIR   = "Datasets/Real_Planets"
ANOMALY_DIR        = "Datasets/Anomalies"
MODEL_DIR          = "Models"
PLOT_DIR           = "Datasets/Plots"
LOG_PATH           = "Models/training_log_v3.csv"

FIXED_LEN          = 4096
LATENT_DIM         = 128
PROJ_DIM           = 64
BATCH_SIZE         = 4          # 6 GB VRAM — must stay low
GRAD_ACCUM         = 64         # effective batch = 256
EPOCHS             = 30         # 25 epochs — enough with weighted loss
LEARNING_RATE      = 1e-4
VAL_SPLIT          = 0.10
RECON_WEIGHT       = 0.7
CONTRASTIVE_WEIGHT = 0.3
TEMPERATURE        = 0.07
SAVE_EVERY         = 5
WARMUP_EPOCHS      = 5          # shorter warmup for fewer epochs
NUM_WORKERS        = min(6, os.cpu_count() // 2)   # safe for i7
USE_AMP            = True       # CRITICAL — halves VRAM on Ada arch

# Dataset size — reduced to cut epoch time to ~6-8 min each
MAX_NORMAL_TRAIN   = 150000      # was 75000
MAX_ANOMALY_TRAIN  = 25000      # was 25000
MAX_PLANET_TRAIN   = None       # keep all (~22 files, negligible)
RANDOM_SEED        = 42

# Early stopping
PATIENCE           = 8          # stop if no improvement for 8 epochs

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────

class LightCurveDataset(Dataset):
    def __init__(self, file_paths, labels, augment=True):
        self.file_paths = file_paths
        self.labels     = labels
        self.augment    = augment
        print(f"  Dataset: {len(file_paths):,} curves | "
              f"Anomalies: {sum(labels):,} | Normal: {len(labels)-sum(labels):,}")

    def __len__(self):
        return len(self.file_paths)

    def _augment(self, flux):
        x = flux.copy()
        noise_scale = np.random.uniform(0.001, 0.01)
        x += (np.random.randn(len(x)) * noise_scale).astype(np.float32)
        x *= np.random.uniform(0.95, 1.05)
        max_shift = len(x) // 10
        x = np.roll(x, np.random.randint(-max_shift, max_shift))
        return x

    def __getitem__(self, idx):
        path  = self.file_paths[idx]
        label = self.labels[idx]
        flux  = np.load(path)

        # Shape fix — handles any legacy 2048-pt files
        if len(flux) != FIXED_LEN:
            from scipy.interpolate import interp1d
            x_old = np.linspace(0, 1, len(flux))
            x_new = np.linspace(0, 1, FIXED_LEN)
            flux  = interp1d(x_old, flux, kind="linear")(x_new).astype(np.float32)

        if self.augment:
            x_orig = torch.tensor(flux,               dtype=torch.float32).unsqueeze(0)
            x_aug1 = torch.tensor(self._augment(flux), dtype=torch.float32).unsqueeze(0)
            x_aug2 = torch.tensor(self._augment(flux), dtype=torch.float32).unsqueeze(0)
        else:
            x_orig = torch.tensor(flux, dtype=torch.float32).unsqueeze(0)
            x_aug1 = x_orig.clone()
            x_aug2 = x_orig.clone()

        return x_orig, x_aug1, x_aug2, label


def build_combined_dataset(processed_dir, real_planets_dir, anomaly_dir):
    file_paths = []
    labels     = []

    # Normal stars — skip Q0/Q1 commissioning quarters (instrumental artifacts)
    SKIP_QUARTERS = ["2009131", "2009166"]
    print(f"  Loading Kepler_Processed from {processed_dir}...")
    all_normal = sorted([
        f for f in os.listdir(processed_dir)
        if f.endswith(".npy") and not any(q in f for q in SKIP_QUARTERS)
    ])
    if MAX_NORMAL_TRAIN and len(all_normal) > MAX_NORMAL_TRAIN:
        rng        = np.random.default_rng(RANDOM_SEED)
        all_normal = rng.choice(all_normal, size=MAX_NORMAL_TRAIN, replace=False).tolist()
        print(f"    Subsampled to {len(all_normal):,} normal curves (Q0/Q1 excluded)")
    else:
        print(f"    Found {len(all_normal):,} normal curves (Q0/Q1 excluded)")
    for f in all_normal:
        file_paths.append(os.path.join(processed_dir, f))
        labels.append(0)

    # Planet hosts
    print(f"  Loading Real_Planets from {real_planets_dir}...")
    planet_files = sorted([f for f in os.listdir(real_planets_dir) if f.endswith(".npy")])
    print(f"    Found {len(planet_files):,} planet host curves")
    for f in planet_files:
        file_paths.append(os.path.join(real_planets_dir, f))
        labels.append(1)

    # Synthetic anomalies
    print(f"  Loading Anomalies from {anomaly_dir}...")
    all_anom = sorted([f for f in os.listdir(anomaly_dir) if f.endswith(".npy")])
    if MAX_ANOMALY_TRAIN and len(all_anom) > MAX_ANOMALY_TRAIN:
        rng      = np.random.default_rng(RANDOM_SEED)
        all_anom = rng.choice(all_anom, size=MAX_ANOMALY_TRAIN, replace=False).tolist()
        print(f"    Subsampled to {len(all_anom):,} anomaly curves")
    else:
        print(f"    Found {len(all_anom):,} anomaly curves")
    for f in all_anom:
        file_paths.append(os.path.join(anomaly_dir, f))
        labels.append(1)

    n_total   = len(file_paths)
    n_anom    = sum(labels)
    n_normal  = n_total - n_anom
    print(f"\n  TRAINING SET: {n_total:,} curves | "
          f"Normal: {n_normal:,} | Anomaly/Planet: {n_anom:,}")
    return file_paths, labels


# ─────────────────────────────────────────
# SCHEDULER
# ─────────────────────────────────────────

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, eta_min=1e-6):
        self.optimizer     = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs  = total_epochs
        self.eta_min       = eta_min
        self.base_lr       = optimizer.param_groups[0]["lr"]
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        e = self.current_epoch
        if e <= self.warmup_epochs:
            lr = self.base_lr * (e / self.warmup_epochs)
        else:
            progress = (e - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1 + np.cos(np.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


# ─────────────────────────────────────────
# TRAIN / VALIDATE
# ─────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, scaler, use_amp, grad_accum_steps):
    model.train()
    total_loss = 0.0
    total_mse  = 0.0
    total_con  = 0.0
    n_batches  = 0

    optimizer.zero_grad()

    for step, (x_orig, x_aug1, x_aug2, labels) in enumerate(loader):
        x_orig = x_orig.to(device, non_blocking=True)
        x_aug1 = x_aug1.to(device, non_blocking=True)
        x_aug2 = x_aug2.to(device, non_blocking=True)

        labels_dev = labels.to(device)

        with autocast(device_type="cuda", enabled=use_amp):
            z_orig, x_recon, z_proj_orig   = model(x_orig)
            _,      _,       z_proj_aug1   = model(x_aug1)
            _,      _,       z_proj_aug2   = model(x_aug2)

            # Weighted recon loss — anomalies get 3x penalty
            # so model learns to reconstruct them poorly (higher score)
            anomaly_weight   = torch.where(
                labels_dev == 1,
                torch.tensor(3.0, device=device),
                torch.tensor(1.0, device=device)
            )
            per_sample_mse   = nn.MSELoss(reduction="none")(x_recon, x_orig).mean(dim=[1, 2])
            recon_loss       = (per_sample_mse * anomaly_weight).mean()
            contrastive_loss = infonce_loss(z_proj_aug1, z_proj_aug2, temperature=TEMPERATURE)
            loss             = (RECON_WEIGHT * recon_loss +
                                CONTRASTIVE_WEIGHT * contrastive_loss) / grad_accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps
        total_mse  += per_sample_mse.mean().item()
        total_con  += contrastive_loss.item()
        n_batches  += 1

    return (total_loss / n_batches,
            total_mse  / n_batches,
            total_con  / n_batches)


def validate(model, loader, device, use_amp):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for x_orig, x_aug1, x_aug2, labels in loader:
            x_orig = x_orig.to(device, non_blocking=True)
            x_aug1 = x_aug1.to(device, non_blocking=True)
            x_aug2 = x_aug2.to(device, non_blocking=True)

            with autocast(device_type="cuda", enabled=use_amp):
                z_orig, x_recon, z_proj_orig = model(x_orig)
                _,      _,       z_proj_aug1  = model(x_aug1)
                _,      _,       z_proj_aug2  = model(x_aug2)

                recon_loss       = mse_loss(x_recon, x_orig)
                contrastive_loss = infonce_loss(z_proj_aug1, z_proj_aug2,
                                               temperature=TEMPERATURE)
                loss = (RECON_WEIGHT * recon_loss +
                        CONTRASTIVE_WEIGHT * contrastive_loss)

            total_loss += loss.item()

    return total_loss / len(loader)


def save_loss_plot(train_losses, val_losses, lrs, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(train_losses, label="Train", color="steelblue")
    axes[0].plot(val_losses,   label="Val",   color="crimson")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(lrs, color="darkorange")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Learning Rate")
    axes[1].set_title("LR Schedule (Warmup + Cosine)")
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("LightAnomaly v3 — RTX 4050 optimised", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = USE_AMP and torch.cuda.is_available()
    scaler  = GradScaler(enabled=use_amp)

    # ── GPU info print ──
    print(f"\n{'='*62}")
    print(f"  LIGHTANOMALY V3 — RTX 4050 6 GB optimised")
    print(f"{'='*62}")
    print(f"  Device     : {device}")
    if torch.cuda.is_available():
        print(f"  GPU        : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM total : "
              f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
    print(f"  AMP        : {use_amp}")
    print(f"  Batch size : {BATCH_SIZE} x {GRAD_ACCUM} accum = "
          f"{BATCH_SIZE * GRAD_ACCUM} effective")
    print(f"  Epochs     : {EPOCHS}  (early stop patience={PATIENCE})")
    print(f"  LR         : {LEARNING_RATE}  warmup={WARMUP_EPOCHS} epochs")
    print(f"  Workers    : {NUM_WORKERS}")
    print(f"  Dataset    : Normal≤{MAX_NORMAL_TRAIN}, "
          f"Anomaly≤{MAX_ANOMALY_TRAIN}, Planet=all")
    print(f"{'='*62}\n")

    # ── Dataset ──
    file_paths, labels = build_combined_dataset(
        PROCESSED_DIR, REAL_PLANETS_DIR, ANOMALY_DIR
    )

    total_size    = len(file_paths)
    val_size      = int(total_size * VAL_SPLIT)
    train_size    = total_size - val_size
    rng           = torch.Generator().manual_seed(42)
    all_indices   = torch.randperm(total_size, generator=rng).tolist()
    train_indices = all_indices[:train_size]
    val_indices   = all_indices[train_size:]

    train_files  = [file_paths[i] for i in train_indices]
    train_labels = [labels[i]     for i in train_indices]
    val_files    = [file_paths[i] for i in val_indices]
    val_labels   = [labels[i]     for i in val_indices]

    train_ds = LightCurveDataset(train_files,  train_labels, augment=True)
    val_ds   = LightCurveDataset(val_files,    val_labels,   augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=(NUM_WORKERS > 0),
        prefetch_factor=2 if NUM_WORKERS > 0 else None
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=(NUM_WORKERS > 0),
        prefetch_factor=2 if NUM_WORKERS > 0 else None
    )

    print(f"\n  Train: {len(train_ds):,} | Val: {len(val_ds):,}")
    print(f"  Train batches per epoch: {len(train_loader):,}")

    # ── Model ──
    model        = HybridAnomalyNet().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {total_params:,}\n")

    # ── Optimiser & Scheduler ──
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
    )
    scheduler = WarmupCosineScheduler(optimizer, WARMUP_EPOCHS, EPOCHS)

    # ── Loop state ──
    train_losses    = []
    val_losses      = []
    lr_history      = []
    best_val        = float("inf")
    best_epoch      = 0
    patience_counter = 0
    log_rows        = []

    print(f"{'─'*72}")
    print(f"  {'Ep':>3}  {'Train':>10}  {'Val':>10}  "
          f"{'MSE':>9}  {'Con':>9}  {'LR':>9}  {'Time':>6}")
    print(f"{'─'*72}")

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_mse, train_con = train_one_epoch(
            model, train_loader, optimizer, device, scaler, use_amp, GRAD_ACCUM
        )
        val_loss   = validate(model, val_loader, device, use_amp)
        lr         = scheduler.step()
        epoch_time = time.time() - epoch_start

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        lr_history.append(lr)

        # ── Early stopping + checkpoint ──
        if val_loss < best_val:
            best_val        = val_loss
            best_epoch      = epoch
            patience_counter = 0
            torch.save({
                "epoch"      : epoch,
                "model_state": model.state_dict(),
                "optimizer"  : optimizer.state_dict(),
                "val_loss"   : val_loss,
                "train_loss" : train_loss,
                "config"     : {
                    "latent_dim": LATENT_DIM,
                    "proj_dim"  : PROJ_DIM,
                    "signal_len": FIXED_LEN
                }
            }, os.path.join(MODEL_DIR, "best_model_v3.pt"))
            best_flag = "  ← BEST"
        else:
            patience_counter += 1
            best_flag = f"  (no imp {patience_counter}/{PATIENCE})"

        # Periodic checkpoint
        if epoch % SAVE_EVERY == 0:
            torch.save(
                model.state_dict(),
                os.path.join(MODEL_DIR, f"checkpoint_epoch_{epoch:03d}_v3.pt")
            )

        print(f"  {epoch:>3}  {train_loss:>10.6f}  {val_loss:>10.6f}  "
              f"{train_mse:>9.6f}  {train_con:>9.6f}  "
              f"{lr:>9.2e}  {epoch_time:>5.1f}s{best_flag}")

        log_rows.append({
            "epoch"      : epoch,
            "train_loss" : train_loss,
            "val_loss"   : val_loss,
            "mse"        : train_mse,
            "contrastive": train_con,
            "lr"         : lr,
            "time_sec"   : round(epoch_time, 2)
        })

        # ── Free VRAM between epochs ──
        torch.cuda.empty_cache()
        gc.collect()

        # ── Early stop check ──
        if patience_counter >= PATIENCE:
            print(f"\n  ★ Early stopping at epoch {epoch} — "
                  f"no improvement for {PATIENCE} epochs.")
            break

    print(f"{'─'*72}")

    # ── Save log ──
    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)

    # ── Save plot ──
    plot_path = os.path.join(PLOT_DIR, "training_loss_v3.png")
    save_loss_plot(train_losses, val_losses, lr_history, plot_path)

    print(f"\n{'='*62}")
    print(f"  TRAINING COMPLETE (v3)")
    print(f"{'='*62}")
    print(f"  Best epoch    : {best_epoch}")
    print(f"  Best val loss : {best_val:.6f}")
    print(f"  Model saved   : Models/best_model_v3.pt")
    print(f"  Log saved     : {LOG_PATH}")
    print(f"  Plot saved    : {plot_path}")
    print(f"{'='*62}\n")
    print("  Next step:")
    print("    python anomaly_scoring_v3.py")


if __name__ == "__main__":
    main()