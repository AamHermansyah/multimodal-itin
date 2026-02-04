# Implementation Plan: Global-Local Alignment Enhancement

## Goal

Mengembangkan model ITIN dengan menambahkan **Global-Local Alignment** untuk mengatasi kondisi ketika teks refleksi tidak secara eksplisit menggambarkan region afektif pada gambar.

---

## Background & Motivation

### Masalah pada Arsitektur Saat Ini

```
Arsitektur Saat Ini:
┌─────────────────────────────────────────────────────────────┐
│ LOCAL ALIGNMENT (GatedFusionNew)                            │
│   Region Features [B, 36, 1024] ←→ Token Features [B, T, 1024] │
│   • Attention per region-word pair                          │
│   • Bagus untuk: teks yang eksplisit ("gambar awan sedih")  │
│   • Lemah untuk: teks abstrak yang tidak merujuk region     │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ CONTEXT (Terpisah, tanpa cross-modal alignment)             │
│   • Image Global Context [B, 512] - dari ResNet18           │
│   • Sentence Context [B, 1024] - dari BiGRU pooling         │
│   • Hanya digabung dengan simple concatenation              │
└─────────────────────────────────────────────────────────────┘
```

### Solusi: Simultaneous Global-Local Alignment

```
Arsitektur Baru:
┌─────────────────────────────────────────────────────────────┐
│ LOCAL ALIGNMENT (existing GatedFusionNew)                   │
│   Region [B, 36, D] ←→ Token [B, T, D]                      │
│   Output: local_fused [B, D]                                │
└─────────────────────────────────────────────────────────────┘
                          +
┌─────────────────────────────────────────────────────────────┐
│ GLOBAL ALIGNMENT (NEW: GlobalCrossModalAlignment)           │
│   Holistic Image [B, D] ←→ Sentence [B, D]                  │
│   • Cross-modal attention pada level global                 │
│   • Menangkap hubungan semantik high-level                  │
│   Output: global_fused [B, D]                               │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ ADAPTIVE FUSION                                             │
│   combined = α × local_fused + β × global_fused             │
│   (α, β learnable atau attention-based)                     │
└─────────────────────────────────────────────────────────────┘
```

---

## Proposed Changes

### Component 1: Global Cross-Modal Alignment Module

#### [NEW] `GlobalCrossModalAlignment` class in [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py)

Modul baru untuk alignment pada level global (holistic image ↔ sentence):

```python
class GlobalCrossModalAlignment(nn.Module):
    """
    Global-level cross-modal alignment between holistic image and sentence representations.
    
    Unlike local alignment (region-word), this operates on:
    - Pooled image representation [B, D]
    - Sentence-level text representation [B, D]
    
    This helps when text doesn't explicitly describe visual regions.
    """
    def __init__(self, img_dim: int, txt_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        # Project to common space
        self.img_proj = nn.Linear(img_dim, out_dim)
        self.txt_proj = nn.Linear(txt_dim, out_dim)
        
        # Cross-modal interaction via bilinear attention
        self.bilinear = nn.Bilinear(out_dim, out_dim, out_dim)
        
        # Gating mechanism
        self.gate_fc = nn.Sequential(
            nn.Linear(out_dim * 3, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, 1),
            nn.Sigmoid()
        )
        
        # Output projection
        self.out_proj = nn.Linear(out_dim * 2, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_dim)
        
    def forward(self, img_global: torch.Tensor, txt_global: torch.Tensor):
        """
        Args:
            img_global: [B, img_dim] - holistic image representation
            txt_global: [B, txt_dim] - sentence-level representation
        Returns:
            global_fused: [B, out_dim] - globally aligned multimodal representation
        """
        # Project to common space
        img_proj = self.img_proj(img_global)  # [B, out_dim]
        txt_proj = self.txt_proj(txt_global)  # [B, out_dim]
        
        # Bilinear interaction captures multiplicative relationships
        interaction = self.bilinear(img_proj, txt_proj)  # [B, out_dim]
        interaction = self.dropout(interaction)
        
        # Compute relevance gate: how much global alignment matters
        gate_input = torch.cat([img_proj, txt_proj, interaction], dim=-1)
        gate = self.gate_fc(gate_input)  # [B, 1]
        
        # Gated fusion
        fused = torch.cat([img_proj, txt_proj], dim=-1)
        fused = self.out_proj(fused) * gate + interaction * (1 - gate)
        
        return self.layer_norm(fused)
```

---

### Component 2: Local-Global Fusion Module

#### [NEW] `LocalGlobalFusion` class in [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py)

Modul untuk menggabungkan hasil local dan global alignment secara adaptif:

```python
class LocalGlobalFusion(nn.Module):
    """
    Adaptively combines local (region-word) and global (image-sentence) alignments.
    
    Uses attention to determine the optimal balance based on input characteristics.
    """
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        
        # Learnable importance weights via attention
        self.local_importance = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 4, 1)
        )
        self.global_importance = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 4, 1)
        )
        
        # Final projection
        self.fusion_proj = nn.Linear(dim * 2, dim)
        self.layer_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, local_feat: torch.Tensor, global_feat: torch.Tensor):
        """
        Args:
            local_feat: [B, D] - from local region-word alignment
            global_feat: [B, D] - from global image-sentence alignment
        Returns:
            fused: [B, D] - adaptively combined features
        """
        # Compute importance scores
        local_score = self.local_importance(local_feat)   # [B, 1]
        global_score = self.global_importance(global_feat) # [B, 1]
        
        # Softmax to get weights
        scores = torch.cat([local_score, global_score], dim=-1)  # [B, 2]
        weights = F.softmax(scores, dim=-1)  # [B, 2]
        
        # Weighted combination
        weighted_local = local_feat * weights[:, 0:1]
        weighted_global = global_feat * weights[:, 1:2]
        
        # Concatenate and project
        combined = torch.cat([weighted_local, weighted_global], dim=-1)
        fused = self.fusion_proj(combined)
        fused = self.dropout(fused)
        
        # Residual with local (preserve local information)
        fused = self.layer_norm(fused + local_feat)
        
        return fused, weights
```

---

### Component 3: Updated ITINConfig

#### [MODIFY] `ITINConfig` in [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py#L266-L277)

Tambahkan parameter untuk global-local alignment:

```python
@dataclass
class ITINConfig:
    img_dim: int = 1024
    embed_size: int = 1024
    hidden_dim: int = 1024
    max_len: int = 100
    num_classes: int = 2
    freeze_bert: bool = True
    dropout: float = 0.1
    w_img_branch: float = 0.2
    w_txt_branch: float = 0.8
    
    # NEW: Global-Local alignment settings
    use_global_alignment: bool = True      # Enable/disable global alignment
    global_img_dim: int = 512              # ResNet18 global feature dim
```

---

### Component 4: Updated ITINEmotionClassifier

#### [MODIFY] `ITINEmotionClassifier` in [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py#L279-L340)

Integrasikan global alignment ke classifier utama:

```python
class ITINEmotionClassifier(nn.Module):
    def __init__(self, cfg: ITINConfig, bert: nn.Module, resnet18: nn.Module):
        super().__init__()
        self.cfg = cfg

        # Existing encoders
        self.img_enc = EncoderImagePrecomp(cfg.img_dim, cfg.embed_size)
        self.txt_enc = BERTGRUContext(
            bert=bert, hidden_dim=cfg.hidden_dim, n_layers=1, bidirectional=True,
            dropout=cfg.dropout, freeze_bert=cfg.freeze_bert
        )
        
        # Existing local alignment
        self.local_fuser = GatedFusionNew(dim=cfg.embed_size, dropout=cfg.dropout)
        
        # Global image encoder
        self.img_global = ImageGlobalEncoder(resnet18)
        
        # NEW: Global cross-modal alignment
        if cfg.use_global_alignment:
            self.global_aligner = GlobalCrossModalAlignment(
                img_dim=cfg.global_img_dim,  # 512 from ResNet18
                txt_dim=cfg.hidden_dim,       # 1024 from BiGRU
                out_dim=cfg.embed_size,       # 1024
                dropout=cfg.dropout
            )
            self.local_global_fusion = LocalGlobalFusion(
                dim=cfg.embed_size, 
                dropout=cfg.dropout
            )

        # Classification heads (updated dimensions)
        fused_dim = cfg.embed_size
        self.fc_img = nn.Sequential(
            nn.Linear(fused_dim + cfg.global_img_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, cfg.num_classes),
        )
        self.fc_txt = nn.Sequential(
            nn.Linear(fused_dim + cfg.hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, cfg.num_classes),
        )

    def forward(self, region_feats, input_ids, attention_mask, image_tensor):
        # Encode regions
        img_seq = self.img_enc(region_feats)  # [B, R, 1024]
        
        # Encode text + get sentence context
        txt_seq, txt_ctx = self.txt_enc(input_ids, attention_mask)  # [B, T, 1024], [B, 1024]
        
        # Local alignment (region ↔ word)
        local_fused, _ = self.local_fuser(img_seq, txt_seq)  # [B, 1024]
        
        # Global image context
        img_ctx = self.img_global(image_tensor)  # [B, 512]
        
        # NEW: Global alignment + fusion
        if self.cfg.use_global_alignment:
            global_fused = self.global_aligner(img_ctx, txt_ctx)  # [B, 1024]
            fused, alignment_weights = self.local_global_fusion(local_fused, global_fused)
        else:
            fused = local_fused
        
        # Classification branches
        logits_img = self.fc_img(torch.cat([fused, img_ctx], dim=-1))
        logits_txt = self.fc_txt(torch.cat([fused, txt_ctx], dim=-1))
        
        logits = self.cfg.w_img_branch * logits_img + self.cfg.w_txt_branch * logits_txt
        return logits
```

---

## Architecture Diagram

```
┌───────────────────────────────────────────────────────────────────────────┐
│                        INPUT                                               │
│   Image [B, 3, 224, 224]          Text [B, T]                             │
└──────────────┬────────────────────────┬───────────────────────────────────┘
               │                        │
    ┌──────────▼──────────┐   ┌─────────▼─────────┐
    │ Faster R-CNN        │   │ BERT + BiGRU      │
    │ (extract_regions)   │   │ (BERTGRUContext)  │
    └──────────┬──────────┘   └─────────┬─────────┘
               │                        │
    ┌──────────▼──────────┐   ┌─────────▼─────────┐
    │ Region Features     │   │ Token Features    │
    │ [B, 36, 1024]       │   │ [B, T, 1024]      │
    └──────────┬──────────┘   └─────────┬─────────┘
               │                        │
               └────────────┬───────────┘
                           │
            ┌──────────────▼──────────────┐
            │   LOCAL ALIGNMENT           │
            │   (GatedFusionNew)          │
            │   Region ↔ Word Attention   │
            └──────────────┬──────────────┘
                           │
                    local_fused [B, 1024]
                           │
    ┌──────────────────────┼──────────────────────┐
    │                      │                      │
    │   ┌──────────────────▼──────────────────┐   │
    │   │      GLOBAL ALIGNMENT (NEW)         │   │
    │   │                                     │   │
    │   │  ┌─────────────┐  ┌─────────────┐   │   │
    │   │  │ ResNet18    │  │ Sentence Ctx│   │   │
    │   │  │ [B, 512]    │  │ [B, 1024]   │   │   │
    │   │  └──────┬──────┘  └──────┬──────┘   │   │
    │   │         │                │          │   │
    │   │         └───────┬────────┘          │   │
    │   │                 │                   │   │
    │   │  ┌──────────────▼──────────────┐    │   │
    │   │  │ GlobalCrossModalAlignment   │    │   │
    │   │  │ (Bilinear + Gated Fusion)   │    │   │
    │   │  └──────────────┬──────────────┘    │   │
    │   │                 │                   │   │
    │   │          global_fused [B, 1024]     │   │
    │   └─────────────────┬───────────────────┘   │
    │                     │                       │
    └─────────────────────┼───────────────────────┘
                          │
           ┌──────────────▼──────────────┐
           │   LOCAL-GLOBAL FUSION       │
           │   Adaptive weighting:       │
           │   α × local + β × global    │
           └──────────────┬──────────────┘
                          │
                   fused [B, 1024]
                          │
           ┌──────────────▼──────────────┐
           │   CLASSIFICATION            │
           │   FC Layers + Softmax       │
           └──────────────┬──────────────┘
                          │
                   logits [B, num_classes]
```

---

## Verification Plan

### Automated Tests

1. **Unit Test**: Verifikasi dimensi output setiap modul baru
   ```bash
   python -c "
   import torch
   from itin_model import GlobalCrossModalAlignment, LocalGlobalFusion
   
   # Test GlobalCrossModalAlignment
   gca = GlobalCrossModalAlignment(512, 1024, 1024)
   img = torch.randn(4, 512)
   txt = torch.randn(4, 1024)
   out = gca(img, txt)
   assert out.shape == (4, 1024), f'Expected (4, 1024), got {out.shape}'
   
   # Test LocalGlobalFusion
   lgf = LocalGlobalFusion(1024)
   local = torch.randn(4, 1024)
   global_ = torch.randn(4, 1024)
   fused, weights = lgf(local, global_)
   assert fused.shape == (4, 1024)
   assert weights.shape == (4, 2)
   print('All tests passed!')
   "
   ```

2. **Training Test**: Jalankan training singkat untuk memastikan backpropagation berfungsi
   ```bash
   python train_itin.py --dataset_dir "./Dataset" --epochs 2 --batch_size 8
   ```

### Manual Verification

1. Bandingkan akurasi model dengan dan tanpa global alignment
2. Visualisasi alignment weights untuk melihat kapan global vs local alignment lebih dominan
3. Test pada kasus spesifik: teks abstrak yang tidak eksplisit merujuk region visual

---

## Backward Compatibility

- Flag `use_global_alignment` dalam config memungkinkan disable fitur baru
- Checkpoint lama tetap bisa di-load dengan menambahkan handling:
  ```python
  if 'global_aligner' not in state_dict:
      # Old checkpoint without global alignment
      cfg.use_global_alignment = False
  ```

---

## Files to Modify

| File | Change Type | Description |
|------|-------------|-------------|
| [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py) | MODIFY | Add new modules and update classifier |
| [train_itin.py](file:///c:/Users/Asus/Desktop/TA/Program/train_itin.py) | MINOR | No changes needed (auto-uses new config) |
| [predict.py](file:///c:/Users/Asus/Desktop/TA/Program/predict.py) | MINOR | Add backward compat for old checkpoints |
