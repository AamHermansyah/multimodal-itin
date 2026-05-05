"""
itin_model_ablation.py
Model terkonfigurasi untuk Ablation Study Skenario 2-5.

Setiap skenario mengaktifkan SATU komponen tambahan di atas arsitektur Baseline (Skenario 1):
  Skenario 2 (+ VA Features)           : use_va=True
  Skenario 3 (+ Two-Stage Attention)   : use_two_stage=True
  Skenario 4 (+ Dual Branch)           : use_dual_branch=True
  Skenario 5 (+ Residual + SummaryAttn): use_residual_summary=True

Komponen yang SELALU sama dengan Skenario 1 (Baseline):
  - Region encoder  : Linear(img_dim -> embed_size), tanpa L2-norm
  - Text encoder    : BERT-base-uncased + BiGRU 1024-d
  - Global image    : ResNet18 512-d
  - Optimizer       : Adam (train_itin_ablation.py)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Utilities
# -------------------------

def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    norm = torch.sqrt(torch.sum(x ** 2, dim=dim, keepdim=True) + eps)
    return x / norm


def qkv_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout: Optional[nn.Module] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Scaled dot-product attention.
    query: [B, Lq, D]  key: [B, Lk, D]  value: [B, Lk, D]
    Returns: out [B, Lq, D], attn [B, Lq, Lk]
    """
    dk = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(dk)
    attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn = dropout(attn)
    return torch.matmul(attn, value), attn


# -------------------------
# Shared sub-modules
# -------------------------

class SummaryAttn(nn.Module):
    """Meringkas sequence [B, L, D] menjadi satu vektor [B, D] via learned attention."""

    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.mlp(x).squeeze(-1)           # [B, L]
        w = torch.softmax(scores, dim=-1)           # [B, L]
        return torch.bmm(w.unsqueeze(1), x).squeeze(1)  # [B, D]


class BERTGRUContext(nn.Module):
    """BERT-base-uncased -> BiGRU. Returns (token_feats [B,T,D], sent_ctx [B,D])."""

    def __init__(
        self,
        bert: nn.Module,
        hidden_dim: int = 1024,
        n_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.1,
        freeze_bert: bool = True,
    ):
        super().__init__()
        self.bert = bert
        emb_dim = bert.config.hidden_size
        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional

        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bert_out = self.bert(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state                           # [B, T, 768]
        bert_out = self.dropout(bert_out)
        outs, _ = self.gru(bert_out)                  # [B, T, hidden_dim*2 if bi]
        if self.bidirectional:
            outs = (outs[:, :, : self.hidden_dim] + outs[:, :, self.hidden_dim :]) / 2.0
        sent_ctx = outs.mean(dim=1)                   # [B, hidden_dim]
        return outs, sent_ctx


class ImageGlobalEncoder(nn.Module):
    """ResNet18 backbone (tanpa head FC) -> [B, 512]."""

    def __init__(self, resnet18: nn.Module):
        super().__init__()
        self.backbone = nn.Sequential(*list(resnet18.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).flatten(1)            # [B, 512]


# -------------------------
# Fusion modules
# -------------------------

class ITINFusionAblation(nn.Module):
    """
    Single-stage affinity matrix alignment (Eq. 5-10, Zhu et al. 2022).

    Identik dengan ITINFusionClassic di itin_model_baseline.py, ditambah dua flag opsional:
      use_residual     : Z = o + R  (bukan Z = o)        — untuk Skenario 5
      use_summary_attn : SummaryAttn (bukan avg pooling) — untuk Skenario 5
    """

    def __init__(
        self,
        dim: int,
        k_proj: int = 256,
        dropout: float = 0.1,
        use_residual: bool = False,
        use_summary_attn: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.k_proj = k_proj
        self.use_residual = use_residual
        self.use_summary_attn = use_summary_attn

        self.W_hat_r = nn.Linear(dim, k_proj, bias=False)   # Eq. 5
        self.W_hat_t = nn.Linear(dim, k_proj, bias=False)
        self.W_o = nn.Linear(2 * dim, dim)                   # Eq. 10
        self.dropout = nn.Dropout(dropout)

        if use_summary_attn:
            self.summary_attn = SummaryAttn(dim, dropout=dropout)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, R: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """
        R: [B, m, D]  region features
        W: [B, T, D]  text token features
        Returns: C [B, D]
        """
        # Eq. 5: affinity
        proj_r = self.W_hat_r(R)                                    # [B, m, k]
        proj_t = self.W_hat_t(W)                                    # [B, T, k]
        A = torch.bmm(proj_r, proj_t.transpose(1, 2))               # [B, m, T]

        # Eq. 6: scaled softmax
        A_tilde = F.softmax(A / math.sqrt(self.k_proj), dim=-1)     # [B, m, T]

        # Eq. 7: weighted text aggregation per region
        U = torch.bmm(A_tilde, W)                                   # [B, m, D]

        # Eq. 8: element-wise gate
        gate = torch.sigmoid(R * U)                                  # [B, m, D]

        # Eq. 9: gated concat
        c = gate.repeat(1, 1, 2) * torch.cat([R, U], dim=-1)        # [B, m, 2D]

        # Eq. 10: output projection (ReLU, tanpa dropout pada c — sesuai paper)
        o = F.relu(self.W_o(c))                                      # [B, m, D]

        # Optional residual (Skenario 5)
        Z = o + R if self.use_residual else o                        # [B, m, D]

        # Sequence reduction
        if self.use_summary_attn:
            C = self.summary_attn(Z)                                 # [B, D]
        else:
            C = Z.mean(dim=1)                                        # [B, D]

        return C


class TwoStageQKVFusion(nn.Module):
    """
    Two-stage QKV cross-attention (identik dengan GatedFusionNew di itin_model.py)
    KECUALI sequence reduction menggunakan average pooling (bukan SummaryAttn).

    Avg pooling digunakan agar Skenario 3 hanya menguji TWO-STAGE ATTENTION,
    tidak tumpang tindih dengan komponen SummaryAttn yang diuji di Skenario 5.

    Returns: (C_img [B, D], C_txt [B, D])
    """

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.dropout = nn.Dropout(dropout)

        # Stage 1 projections
        self.img_key_fc = nn.Linear(dim, dim)
        self.img_query_fc = nn.Linear(dim, dim)
        self.txt_key_fc = nn.Linear(dim, dim)
        self.txt_query_fc = nn.Linear(dim, dim)

        # Stage 2 projections (refined)
        self.w_img_key_fc = nn.Linear(dim, dim)
        self.w_img_query_fc = nn.Linear(dim, dim)
        self.w_txt_key_fc = nn.Linear(dim, dim)
        self.w_txt_query_fc = nn.Linear(dim, dim)

        # Fusion MLP: [B, L, 2D] -> [B, L, D]  (+ residual dalam forward)
        self.fuse_img = nn.Linear(dim * 2, dim)
        self.fuse_txt = nn.Linear(dim * 2, dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self, v1: torch.Tensor, v2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        v1: [B, R, D]  region features
        v2: [B, T, D]  text token features
        Returns: (C_img [B, D], C_txt [B, D])
        """
        # --- Stage 1: initial cross-attention ---
        k1 = self.img_key_fc(v1)               # [B, R, D]
        q1 = self.img_query_fc(v1)             # [B, R, D]
        k2 = self.txt_key_fc(v2)               # [B, T, D]
        q2 = self.txt_query_fc(v2)             # [B, T, D]

        # text queries attend to image keys/values  -> text-informed per token
        weighted_v1, _ = qkv_attention(q2, k1, v1, dropout=self.dropout)  # [B, T, D]
        # image queries attend to text keys/values  -> image-informed per region
        weighted_v2, _ = qkv_attention(q1, k2, v2, dropout=self.dropout)  # [B, R, D]

        # --- Stage 2: refined cross-attention ---
        wk1 = self.w_img_key_fc(weighted_v2)
        wq1 = self.w_img_query_fc(weighted_v2)
        wk2 = self.w_txt_key_fc(weighted_v1)
        wq2 = self.w_txt_query_fc(weighted_v1)

        fused_v1, _ = qkv_attention(wq2, wk1, weighted_v2, dropout=self.dropout)  # [B, T, D]
        fused_v2, _ = qkv_attention(wq1, wk2, weighted_v1, dropout=self.dropout)  # [B, R, D]

        # --- Gating: L2-norm cosine similarity ---
        fused_v1 = l2norm(fused_v1, dim=-1)   # [B, T, D]
        fused_v2 = l2norm(fused_v2, dim=-1)   # [B, R, D]
        v1n = l2norm(v1, dim=-1)               # [B, R, D]
        v2n = l2norm(v2, dim=-1)               # [B, T, D]

        gate_v1 = torch.sigmoid(
            torch.sum(v1n * fused_v2, dim=-1, keepdim=True)
        )  # [B, R, 1]
        gate_v2 = torch.sigmoid(
            torch.sum(v2n * fused_v1, dim=-1, keepdim=True)
        )  # [B, T, 1]

        # --- Fusion: gated concat + projection + residual ---
        co_v1 = torch.cat([v1, fused_v2], dim=-1) * gate_v1   # [B, R, 2D]
        co_v2 = torch.cat([v2, fused_v1], dim=-1) * gate_v2   # [B, T, 2D]

        co_v1 = self.fuse_img(co_v1) + v1      # [B, R, D]
        co_v2 = self.fuse_txt(co_v2) + v2      # [B, T, D]

        # --- Sequence reduction: average pooling ---
        C_img = co_v1.mean(dim=1)              # [B, D]
        C_txt = co_v2.mean(dim=1)              # [B, D]
        return C_img, C_txt


# -------------------------
# Config
# -------------------------

@dataclass
class AblationConfig:
    img_dim: int = 2048           # dimensi fitur region (ResNet50/101 = 2048)
    embed_size: int = 1024        # shared embedding dim
    max_len: int = 100
    num_classes: int = 2          # Happiness / Sadness
    freeze_bert: bool = True
    dropout: float = 0.1
    lam: float = 0.2              # bobot F1 dalam feature-level fusion (Skenario 2,3,5)
    k_proj: int = 256             # dimensi proyeksi affinity matrix
    w_img: float = 0.7            # bobot branch image di dual-branch (Skenario 4)
    w_txt: float = 0.3            # bobot branch text di dual-branch (Skenario 4)

    # Component flags — aktifkan SATU per skenario
    use_va: bool = False               # Skenario 2: + VA Features
    va_proj_dim: int = 64
    use_two_stage: bool = False        # Skenario 3: + Two-Stage Attention
    use_dual_branch: bool = False      # Skenario 4: + Dual Branch (logit-level)
    use_residual_summary: bool = False # Skenario 5: + Residual + SummaryAttn


# -------------------------
# Main classifier
# -------------------------

class ITINAblationClassifier(nn.Module):
    """
    Unified ITIN classifier untuk Ablation Study Skenario 2-5.

    Arsitektur yang SELALU ada (identik Skenario 1 Baseline):
      - img_enc    : Linear(img_dim -> embed_size), tanpa L2-norm
      - txt_enc    : BERTGRUContext (BERT + BiGRU 1024-d)
      - img_global : ImageGlobalEncoder (ResNet18 -> 512-d)

    Komponen kondisional berdasarkan cfg flags:
      use_two_stage       → fuser = TwoStageQKVFusion, returns (C_img, C_txt)
      (default)           → fuser = ITINFusionAblation, returns C (shared)
      use_residual_summary → ITINFusionAblation dengan residual + SummaryAttn

      use_dual_branch     → logit-level fusion (0.7/0.3) via fc_img + fc_txt
      (default)           → feature-level fusion (λF1 + (1-λ)F2) via mlp_f1 + mlp_f2 + fc

      use_va              → va_proj: Linear(2 -> 64), hasil concat ke F_fused sebelum fc
    """

    def __init__(self, cfg: AblationConfig, bert: nn.Module, resnet18: nn.Module):
        super().__init__()
        self.cfg = cfg
        D = cfg.embed_size

        # Region encoder: Linear tanpa L2-norm (sama seperti Baseline)
        self.img_enc = nn.Linear(cfg.img_dim, D)
        nn.init.xavier_uniform_(self.img_enc.weight)
        nn.init.zeros_(self.img_enc.bias)

        # Text encoder
        self.txt_enc = BERTGRUContext(
            bert=bert,
            hidden_dim=D,
            n_layers=1,
            bidirectional=True,
            dropout=cfg.dropout,
            freeze_bert=cfg.freeze_bert,
        )

        # Global image encoder
        self.img_global = ImageGlobalEncoder(resnet18)

        # Fusion module
        if cfg.use_two_stage:
            self.fuser = TwoStageQKVFusion(dim=D, dropout=cfg.dropout)
        else:
            self.fuser = ITINFusionAblation(
                dim=D,
                k_proj=cfg.k_proj,
                dropout=cfg.dropout,
                use_residual=cfg.use_residual_summary,
                use_summary_attn=cfg.use_residual_summary,
            )

        # VA projection (Skenario 2 only)
        if cfg.use_va:
            self.va_proj = nn.Sequential(
                nn.Linear(2, cfg.va_proj_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
            )
            va_extra = cfg.va_proj_dim
        else:
            self.va_proj = None
            va_extra = 0

        # Classifiers
        if cfg.use_dual_branch:
            # Logit-level dual branch
            # Branch A (image-centric): cat(C_img[D], V[512], va[va_extra])
            self.fc_img = nn.Sequential(
                nn.Linear(D + 512 + va_extra, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
                nn.Linear(64, cfg.num_classes),
            )
            # Branch B (text-centric): cat(C_txt[D], S[D], va[va_extra])
            self.fc_txt = nn.Sequential(
                nn.Linear(D + D + va_extra, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
                nn.Linear(64, cfg.num_classes),
            )
        else:
            # Feature-level fusion: λF1 + (1-λ)F2
            # F1 = mlp_f1(cat(V[512], C_img[D])) -> [D]
            self.mlp_f1 = nn.Sequential(
                nn.Linear(512 + D, D),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
            )
            # F2 = mlp_f2(cat(S[D], C_txt[D])) -> [D]
            self.mlp_f2 = nn.Sequential(
                nn.Linear(D + D, D),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
            )
            # Final classifier: F_fused[D + va_extra] -> num_classes
            self.fc = nn.Linear(D + va_extra, cfg.num_classes)

    def forward(
        self,
        region_feats: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        image_tensor: torch.Tensor,
        va: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        region_feats  : [B, m, img_dim]
        input_ids     : [B, T]
        attention_mask: [B, T]
        image_tensor  : [B, 3, 224, 224]
        va            : [B, 2] (valence, arousal) atau None
        Returns       : logits [B, num_classes]
        """
        # 1. Region encoding (tanpa L2-norm)
        R = self.img_enc(region_feats)               # [B, m, D]

        # 2. Text encoding
        W, S = self.txt_enc(input_ids, attention_mask)  # [B, T, D], [B, D]

        # 3. Cross-modal alignment
        if self.cfg.use_two_stage:
            C_img, C_txt = self.fuser(R, W)          # [B, D], [B, D]
        else:
            C = self.fuser(R, W)                     # [B, D]
            C_img = C_txt = C

        # 4. Global image context
        V = self.img_global(image_tensor)             # [B, 512]

        # 5. VA features (Skenario 2 only)
        va_feat: Optional[torch.Tensor] = None
        if self.cfg.use_va and self.va_proj is not None:
            if va is None:
                va = torch.zeros(
                    region_feats.size(0), 2, device=region_feats.device
                )
            va_feat = self.va_proj(va)               # [B, 64]

        # 6. Classification
        if self.cfg.use_dual_branch:
            # Logit-level dual branch
            if va_feat is not None:
                img_in = torch.cat([C_img, V, va_feat], dim=-1)
                txt_in = torch.cat([C_txt, S, va_feat], dim=-1)
            else:
                img_in = torch.cat([C_img, V], dim=-1)    # [B, D+512]
                txt_in = torch.cat([C_txt, S], dim=-1)    # [B, D+D]
            logits_img = self.fc_img(img_in)
            logits_txt = self.fc_txt(txt_in)
            return self.cfg.w_img * logits_img + self.cfg.w_txt * logits_txt
        else:
            # Feature-level fusion
            F1 = self.mlp_f1(torch.cat([V, C_img], dim=-1))       # [B, D]
            F2 = self.mlp_f2(torch.cat([S, C_txt], dim=-1))       # [B, D]
            F_fused = self.cfg.lam * F1 + (1.0 - self.cfg.lam) * F2  # [B, D]
            if va_feat is not None:
                F_fused = torch.cat([F_fused, va_feat], dim=-1)   # [B, D+64]
            return self.fc(F_fused)                                # [B, num_classes]
