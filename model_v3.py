"""
=============================================================
model_v3.py — LightAnomaly v3 Architecture
Project: LightAnomaly v3 — Hybrid CNN + BiLSTM + BERT-Transformer for Kepler Light Curve Anomaly Detection
=============================================================

ARCHITECTURE — HybridAnomalyNet

Input: (batch, 1, 4096) — single channel, 4096 time steps.

CNN Front-End (feature extractor):
  Conv1d(1,   32,  kernel=7, stride=2, padding=3) → BatchNorm1d(32)  → GELU  # → (B, 32, 2048)
  Conv1d(32,  64,  kernel=5, stride=2, padding=2) → BatchNorm1d(64)  → GELU  # → (B, 64, 1024)
  Conv1d(64,  128, kernel=3, stride=2, padding=1) → BatchNorm1d(128) → GELU  # → (B, 128, 512)
  Conv1d(128, 256, kernel=3, stride=2, padding=1) → BatchNorm1d(256) → GELU  # → (B, 256, 256)

After these 4 blocks: output shape is (B, 256, 256).
Transpose to (B, 256, 256) → permute to (B, 256, 256) where the sequence length is 256 and feature dim is 256.
In code: x = x.permute(0, 2, 1) → shape (B, 256, 256). This is the input to the BiLSTM.

BiLSTM Middle:
  nn.LSTM(
      input_size=256,
      hidden_size=256,
      num_layers=2,
      batch_first=True,
      bidirectional=True,
      dropout=0.1
  )

Output shape: (B, 256, 512) because bidirectional doubles hidden size.
Apply a linear projection: nn.Linear(512, 256) → shape (B, 256, 256).

BERT-style Transformer Top:

Use nn.TransformerEncoder with:
  encoder_layer = nn.TransformerEncoderLayer(
      d_model=256,
      nhead=8,
      dim_feedforward=512,
      dropout=0.1,
      activation='gelu',
      batch_first=True,
      norm_first=True        # pre-norm for training stability
  )
  transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

Add a learnable positional embedding: nn.Embedding(256, 256) (256 positions, 256 dims).
Add it to the sequence before the transformer.
Output shape: (B, 256, 256).

Bottleneck (sequence → embedding):

Global average pool over the sequence dimension:
  z_seq = x.mean(dim=1) → shape (B, 256).
Then FC: Linear(256, 128) → GELU → Linear(128, 128) → final embedding shape (B, 128).

Projection Head (for contrastive loss, training only):

Linear(128, 128) → GELU → Linear(128, 64) → L2 normalize → shape (B, 64).

Decoder (reconstruction):

Input: (B, 128) embedding.

Linear(128, 256 * 16) → reshape to (B, 256, 16)
ConvTranspose1d(256, 128, kernel=4, stride=4) → BatchNorm1d → GELU  # → (B, 128, 64)
ConvTranspose1d(128, 64,  kernel=4, stride=4) → BatchNorm1d → GELU  # → (B, 64, 256)
ConvTranspose1d(64,  32,  kernel=4, stride=4) → BatchNorm1d → GELU  # → (B, 32, 1024)
ConvTranspose1d(32,  1,   kernel=4, stride=4)                        # → (B, 1, 4096)

No activation on final layer (linear output for MSE loss).

Loss functions:
  mse_loss = nn.MSELoss()
  infonce_loss(z_i, z_j, temperature=0.07) — standard NT-Xent
  combined_loss: 0.7 * recon + 0.3 * contrastive

Class structure:
  class CNNBlock(nn.Module): ...          # single CNN block with BN + GELU
  class HybridEncoder(nn.Module): ...     # CNN + BiLSTM + Transformer + bottleneck
  class Decoder(nn.Module): ...           # ConvTranspose decoder
  class ProjectionHead(nn.Module): ...    # MLP projection for contrastive
  class HybridAnomalyNet(nn.Module):      # combines all three
      def forward(self, x):
          return z, x_recon, z_proj       # same interface as ContrastiveAutoencoder
      def encode(self, x): ...
      def reconstruct(self, x): ...

Sanity check at bottom: creates model, passes (4, 1, 4096) tensor, prints shapes, params, loss.
=============================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
SIGNAL_LEN   = 4096
LATENT_DIM   = 128      # Final embedding dimension
PROJ_DIM     = 64       # Projection head output dimension
# ─────────────────────────────────────────


class CNNBlock(nn.Module):
    """Single CNN block: Conv1d + BatchNorm1d + GELU"""
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class HybridEncoder(nn.Module):
    """
    Hybrid Encoder: CNN Front-End + BiLSTM + BERT-style Transformer + Bottleneck
    Input:  (B, 1, 4096)
    Output: (B, 128) embedding
    """
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        
        # CNN Front-End (4 blocks)
        self.cnn_blocks = nn.Sequential(
            CNNBlock(1,   32,  kernel_size=7, stride=2, padding=3),   # → (B, 32, 2048)
            CNNBlock(32,  64,  kernel_size=5, stride=2, padding=2),   # → (B, 64, 1024)
            CNNBlock(64,  128, kernel_size=3, stride=2, padding=1),   # → (B, 128, 512)
            CNNBlock(128, 256, kernel_size=3, stride=2, padding=1),   # → (B, 256, 256)
        )
        
        # After CNN: (B, 256, 256) - permute to (B, 256, 256) for sequence processing
        # where seq_len=256, feature_dim=256
        
        # BiLSTM Middle
        self.bilstm = nn.LSTM(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1
        )
        
        # Linear projection after BiLSTM: 512 -> 256 (bidirectional doubles hidden)
        self.lstm_proj = nn.Linear(512, 256)
        
        # BERT-style Transformer Top
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True  # pre-norm for training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
        
        # Learnable positional embedding
        self.pos_embedding = nn.Embedding(256, 256)  # 256 positions, 256 dims
        
        # Bottleneck: sequence -> embedding
        # Global average pool over sequence dim: (B, 256, 256) -> (B, 256)
        self.bottleneck = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, latent_dim)  # → (B, 128)
        )
        
    def forward(self, x):
        # CNN Front-End
        x = self.cnn_blocks(x)  # (B, 256, 256)
        
        # Permute for sequence processing: (B, 256, 256) -> (B, 256, 256) where seq_len=256
        x = x.permute(0, 2, 1)  # (B, 256, 256) - now (batch, seq_len, features)
        
        # BiLSTM
        x, _ = self.bilstm(x)  # (B, 256, 512)
        x = self.lstm_proj(x)  # (B, 256, 256)
        
        # Add positional embeddings
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)  # (1, 256)
        pos_emb = self.pos_embedding(positions)  # (1, 256, 256)
        x = x + pos_emb
        
        # Transformer
        x = self.transformer(x)  # (B, 256, 256)
        
        # Bottleneck: global average pool over sequence
        x = x.mean(dim=1)  # (B, 256)
        x = self.bottleneck(x)  # (B, 128)
        
        return x


class Decoder(nn.Module):
    """
    Decoder using ConvTranspose1d to reconstruct 4096-point light curve.
    Input:  (B, 128)
    Output: (B, 1, 4096)
    """
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        # FC to expand latent to 256 channels × 16 length
        self.fc = nn.Linear(latent_dim, 256 * 16)
        self.reshape_channels = 256
        self.reshape_len = 16

        self.deconv_blocks = nn.Sequential(
            # (B, 256, 16) → (B, 128, 64)
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=4, padding=0),
            nn.BatchNorm1d(128),
            nn.GELU(),
            # (B, 128, 64) → (B, 64, 256)
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=4, padding=0),
            nn.BatchNorm1d(64),
            nn.GELU(),
            # (B, 64, 256) → (B, 32, 1024)
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=4, padding=0),
            nn.BatchNorm1d(32),
            nn.GELU(),
            # (B, 32, 1024) → (B, 1, 4096)
            nn.ConvTranspose1d(32, 1, kernel_size=4, stride=4, padding=0),
            # No activation on final output — linear for MSE
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, self.reshape_channels, self.reshape_len)
        x = self.deconv_blocks(x)
        return x


class ProjectionHead(nn.Module):
    """
    MLP projection head for contrastive learning.
    Linear(128, 128) → GELU → Linear(128, 64) → L2 Normalize
    """
    def __init__(self, latent_dim=LATENT_DIM, proj_dim=PROJ_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, proj_dim)
        )

    def forward(self, z):
        z_proj = self.net(z)
        return F.normalize(z_proj, dim=1)


class HybridAnomalyNet(nn.Module):
    """
    Full Hybrid Anomaly Network.
    HybridEncoder + Decoder + ProjectionHead
    
    Interface matches ContrastiveAutoencoder:
    - forward(x) returns (z, x_recon, z_proj)
    - encode(x) returns z
    - reconstruct(x) returns x_recon
    """
    def __init__(self, latent_dim=LATENT_DIM, proj_dim=PROJ_DIM):
        super().__init__()
        self.encoder = HybridEncoder(latent_dim)
        self.decoder = Decoder(latent_dim)
        self.proj_head = ProjectionHead(latent_dim, proj_dim)

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        z_proj = self.proj_head(z)
        return z, x_recon, z_proj

    def encode(self, x):
        return self.encoder(x)

    def reconstruct(self, x):
        z = self.encoder(x)
        return self.decoder(z)


# ─────────────────────────────────────────
# LOSS FUNCTIONS
# ─────────────────────────────────────────

mse_loss = nn.MSELoss()


def infonce_loss(z_i, z_j, temperature=0.07):
    """
    Standard InfoNCE / NT-Xent contrastive loss.
    z_i, z_j: (B, D) — two augmented views, L2-normalized projections
    """
    batch_size = z_i.shape[0]
    z = torch.cat([z_i, z_j], dim=0)  # (2B, D)
    sim = torch.mm(z, z.T) / temperature  # (2B, 2B)
    mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    sim.masked_fill_(mask, float("-inf"))
    labels = torch.cat([
        torch.arange(batch_size, 2 * batch_size),
        torch.arange(0, batch_size)
    ]).to(z.device)
    return nn.CrossEntropyLoss()(sim, labels)


def combined_loss(x_recon, x_orig, z_proj1, z_proj2,
                  recon_weight=0.7, contrastive_weight=0.3):
    """
    Combined loss: 0.7 * MSE + 0.3 * InfoNCE
    """
    recon = mse_loss(x_recon, x_orig)
    contrastive = infonce_loss(z_proj1, z_proj2)
    return recon_weight * recon + contrastive_weight * contrastive


# ─────────────────────────────────────────
# QUICK SANITY CHECK
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  MODEL ARCHITECTURE SANITY CHECK (LightAnomaly v3)")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    model = HybridAnomalyNet(LATENT_DIM, PROJ_DIM).to(device)

    x = torch.randn(4, 1, 4096).to(device)
    z, x_recon, z_proj = model(x)

    print(f"\n  Input shape       : {x.shape}")
    print(f"  Latent z shape    : {z.shape}")
    print(f"  Reconstruction    : {x_recon.shape}")
    print(f"  Projection z_proj : {z_proj.shape}")

    # Test losses
    mse = mse_loss(x_recon, x)
    print(f"\n  MSE Loss          : {mse.item():.6f}")

    contrastive = infonce_loss(z_proj, z_proj)
    print(f"  InfoNCE Loss      : {contrastive.item():.6f}")

    total = combined_loss(x_recon, x, z_proj, z_proj)
    print(f"  Combined Loss     : {total.item():.6f}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Total parameters  : {total_params:,}")
    print("\n  All checks passed ✓")
    print("="*60 + "\n")