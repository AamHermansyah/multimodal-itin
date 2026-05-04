"""
itin_model_baseline.py
Skenario 1 Baseline — Arsitektur ITIN Klasik sesuai Zhu et al. (2022).

Perbedaan dari itin_model.py (Full Model / Skenario 6):
  1. Single-stage affinity alignment (TANPA two-stage QKV attention)
  2. Element-wise sigmoid gate: g_i = σ(r_i ⊙ u_i) (TANPA L2-norm dot product)
  3. TANPA residual pada fusion MLP (residual fusion adalah modifikasi orisinal penelitian)
  4. Average pooling untuk sequence reduction (TANPA SummaryAttn)
  5. EncoderImagePrecomp: Linear projection TANPA L2-norm (sesuai Eq. 1 paper)
  6. Feature-level fusion: F = λF1 + (1-λ)F2, λ=0.2 (TANPA logit-level dual branch)
  7. TANPA komponen Valence-Arousal (VA)

Referensi:
  - Zhu, T., et al. (2022). ITIN. IEEE TMM, 25, 3375–3387.
  - Tabel 3.7 BAB 3 laporan penelitian (interpretasi baseline)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Encoders (sama dengan Full Model kecuali keterangan)
# -------------------------

class BERTGRUContext(nn.Module):
    """
    BERT -> BiGRU (sama dengan Full Model, sesuai Eq. 2-4 paper).
    Returns:
      token_feats: [B, T, hidden_dim]  — W (word features)
      sent_ctx:    [B, hidden_dim]     — S (sentence context, mean pooling)
    """
    def __init__(self, bert: nn.Module, hidden_dim: int = 1024,
                 n_layers: int = 1, bidirectional: bool = True, dropout: float = 0.1,
                 freeze_bert: bool = True):
        super().__init__()
        self.bert = bert
        emb_dim = bert.config.hidden_size  # 768 untuk bert-base
        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        bert_out = self.dropout(bert_out)
        outs, _ = self.gru(bert_out)  # [B, T, hidden_dim*2 if bi]
        if self.bidirectional:
            # average fwd/bwd halves (Eq. 4 paper) -> [B, T, hidden_dim]
            outs = (outs[:, :, :self.hidden_dim] + outs[:, :, self.hidden_dim:]) / 2.0
        # S = (1/n) Σ w_i  (Eq. 15 paper)
        sent_ctx = outs.mean(dim=1)
        return outs, sent_ctx


class ImageGlobalEncoder(nn.Module):
    """
    ResNet18 ImageNet-pretrained, output 512-d (Eq. 14 paper).
    Sama dengan Full Model.
    """
    def __init__(self, resnet18: nn.Module):
        super().__init__()
        self.backbone = nn.Sequential(*list(resnet18.children())[:-1])  # -> [B, 512, 1, 1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).flatten(1)  # [B, 512]


# -------------------------
# ITIN Fusion Baseline (single-stage, sesuai Zhu Eq. 5-10)
# -------------------------

class ITINFusionClassic(nn.Module):
    """
    ITIN Cross-modal Alignment + Gating KLASIK sesuai Tabel 3.7 BAB 3 + Zhu (2022).

    Karakteristik baseline (sesuai Tabel 3.7):
      - Single-stage attention (TANPA two-stage refinement dari Full Model)
      - Single output vector C (TANPA dual out_img/out_txt)
      - Element-wise sigmoid gate (TANPA L2-norm dot product)
      - TANPA residual pada fusion MLP (residual fusion = modifikasi orisinal)
      - Average pooling untuk sequence reduction (TANPA SummaryAttn)

    Inputs:
      R: region features  [B, m, d]
      W: word features    [B, n, d]
    Output:
      C: fused alignment vector  [B, d]

    Referensi: Zhu Eq. 5-10, Tabel 3.7 BAB 3.
    """
    def __init__(self, dim: int, k_proj: int = 256, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.k_proj = k_proj  # dimensi proyeksi affinity (k dalam paper)

        # Proyeksi untuk affinity matrix (Eq. 5)
        self.W_hat_r = nn.Linear(dim, k_proj, bias=False)
        self.W_hat_t = nn.Linear(dim, k_proj, bias=False)

        # Fusion MLP: concat [r_i; u_i] (2d) -> d (Eq. 9-10)
        self.W_o = nn.Linear(2 * dim, dim)

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, R: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """
        R: [B, m, d]  — region features (sudah diproyeksi ke embed_size)
        W: [B, n, d]  — word features
        Returns:
          C: [B, d]   — fused multimodal vector
        """
        # Eq. 5: affinity matrix antara setiap region dan setiap kata
        proj_r = self.W_hat_r(R)                              # [B, m, k_proj]
        proj_t = self.W_hat_t(W)                              # [B, n, k_proj]
        A = torch.bmm(proj_r, proj_t.transpose(1, 2))         # [B, m, n]

        # Eq. 6: normalize dengan sqrt(k_proj)
        # Cast ke float32 sebelum softmax: fp16 exp() overflow untuk input >~11,
        # sedangkan A bisa besar karena region features tidak di-L2-normalize (sesuai baseline spec).
        A_tilde = F.softmax((A / math.sqrt(self.k_proj)).float(), dim=-1).to(A.dtype)  # [B, m, n]

        # Eq. 7: U_i = Σ_j (A_tilde_ij * w_j) — agregasi fitur kata per region
        U = torch.bmm(A_tilde, W)                             # [B, m, d]

        # Eq. 8: g_i = σ(r_i ⊙ u_i) — element-wise gate
        gate = torch.sigmoid(R * U)                           # [B, m, d]

        # Eq. 9: c_i = g_i * [r_i; u_i]
        # g_i ∈ ℝ^d, [r_i; u_i] ∈ ℝ^{2d} → broadcast gate ke 2d (lihat Plan §4.2.1 Catatan 1)
        gate_2d = gate.repeat(1, 1, 2)                        # [B, m, 2d]
        c = gate_2d * torch.cat([R, U], dim=-1)               # [B, m, 2d]

        # Eq. 10: o_i = ReLU(W_o * c_i + b_o)  — sesuai paper, TANPA dropout pada c
        o = F.relu(self.W_o(c))                                # [B, m, d]

        # TANPA residual: Z = o  (bukan o + R)
        # Residual fusion (Z = o + R) adalah modifikasi orisinal penelitian.
        # Lihat Tabel 3.7 BAB 3 dan Plan §4.2.1 Catatan 2.
        Z = o

        # Sequence reduction: AVERAGE POOLING (bukan SummaryAttn)
        # SummaryAttn adalah modifikasi orisinal penelitian.
        # Sesuai Tabel 3.7 BAB 3 dan paper §III.A.
        C = Z.mean(dim=1)                                      # [B, d]
        return C


# -------------------------
# Konfigurasi Baseline
# -------------------------

@dataclass
class ITINBaselineConfig:
    img_dim: int = 2048        # dimensi fitur region (ResNet101 = 2048)
    embed_size: int = 1024     # shared embedding dim (= hidden_dim BiGRU)
    max_len: int = 100
    num_classes: int = 2       # Happiness / Sadness
    freeze_bert: bool = True
    dropout: float = 0.1
    lam: float = 0.2           # bobot λ untuk F1 (paper Fig. 6: λ=0.2)
    k_proj: int = 256          # dimensi proyeksi affinity matrix


# -------------------------
# Classifier Baseline
# -------------------------

class ITINBaselineClassifier(nn.Module):
    """
    ITIN Classifier Skenario 1 Baseline — sesuai Zhu et al. (2022).

    Arsitektur (sesuai Tabel 3.7 BAB 3):
      R = Linear(img_dim, embed_size)                       — Eq. 1, TANPA L2-norm
      W, S = BERT + BiGRU                                   — Eq. 2-4, 15
      C = ITINFusionClassic(R, W)                           — single-stage, avg pool
      V = ResNet18(image_tensor)                            — Eq. 14
      F1 = MLP(cat(V, C)) = MLP([512+embed_size] -> embed_size) — Eq. 16
      F2 = MLP(cat(S, C)) = MLP([embed_size+embed_size] -> embed_size) — Eq. 17
      F  = λ * F1 + (1-λ) * F2,  λ=0.2                    — Eq. 18
      logits = Linear(embed_size, num_classes)               — Eq. 19

    TANPA: VA features, dual-branch logit fusion, SummaryAttn, residual fusion.
    """
    def __init__(self, cfg: ITINBaselineConfig, bert: nn.Module, resnet18: nn.Module):
        super().__init__()
        self.cfg = cfg

        # Region encoder: Linear TANPA L2-norm (Eq. 1)
        self.img_enc = nn.Linear(cfg.img_dim, cfg.embed_size)
        nn.init.xavier_uniform_(self.img_enc.weight)
        nn.init.zeros_(self.img_enc.bias)

        # Text encoder: BERT + BiGRU
        self.txt_enc = BERTGRUContext(
            bert=bert,
            hidden_dim=cfg.embed_size,
            n_layers=1,
            bidirectional=True,
            dropout=cfg.dropout,
            freeze_bert=cfg.freeze_bert,
        )

        # Single-stage cross-modal alignment (Eq. 5-10)
        self.fuser = ITINFusionClassic(
            dim=cfg.embed_size,
            k_proj=cfg.k_proj,
            dropout=cfg.dropout,
        )

        # Global image encoder: ResNet18 512-d (Eq. 14)
        self.img_global = ImageGlobalEncoder(resnet18)

        # MLP F1: cat(V[512], C[embed_size]) -> embed_size (Eq. 16)
        self.mlp_f1 = nn.Sequential(
            nn.Linear(512 + cfg.embed_size, cfg.embed_size),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
        )

        # MLP F2: cat(S[embed_size], C[embed_size]) -> embed_size (Eq. 17)
        self.mlp_f2 = nn.Sequential(
            nn.Linear(cfg.embed_size + cfg.embed_size, cfg.embed_size),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
        )

        # Final classifier (Eq. 19)
        self.fc = nn.Linear(cfg.embed_size, cfg.num_classes)

        self.lam = cfg.lam  # λ=0.2 (paper Fig. 6)

    def forward(self,
                region_feats: torch.Tensor,
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor],
                image_tensor: torch.Tensor) -> torch.Tensor:
        """
        region_feats:   [B, m, img_dim]    — precomputed region features
        input_ids:      [B, T]
        attention_mask: [B, T]
        image_tensor:   [B, 3, 224, 224]
        Returns:
          logits: [B, num_classes]
        """
        # Region encoding: Linear projection TANPA L2-norm (Eq. 1)
        R = self.img_enc(region_feats)                         # [B, m, embed_size]

        # Text encoding (Eq. 2-4, 15)
        W, S = self.txt_enc(input_ids, attention_mask)         # [B, T, embed_size], [B, embed_size]

        # Single-stage cross-modal alignment + gating + average pooling (Eq. 5-10)
        C = self.fuser(R, W)                                   # [B, embed_size]

        # Global image context (Eq. 14)
        V = self.img_global(image_tensor)                      # [B, 512]

        # Feature-level fusion (Eq. 16-18)
        F1 = self.mlp_f1(torch.cat([V, C], dim=-1))           # [B, embed_size]
        F2 = self.mlp_f2(torch.cat([S, C], dim=-1))           # [B, embed_size]
        F_final = self.lam * F1 + (1.0 - self.lam) * F2      # [B, embed_size]

        # Classification (Eq. 19)
        logits = self.fc(F_final)                              # [B, num_classes]
        return logits
