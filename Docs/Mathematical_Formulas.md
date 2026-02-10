# 📐 Formula dan Persamaan Matematika

Dokumen ini menjelaskan semua **formula matematika** yang digunakan dalam sistem klasifikasi emosi berbasis ITIN.

---

## 📋 Daftar Isi

1. [Normalisasi](#1-normalisasi)
2. [Mekanisme Attention](#2-mekanisme-attention)
3. [Loss Functions](#3-loss-functions)
4. [Metrik Evaluasi](#4-metrik-evaluasi)
5. [Gating Mechanism](#5-gating-mechanism)

---

## 1. Normalisasi

### L2 Normalization

Digunakan untuk menormalisasi vektor fitur agar memiliki panjang unit:

$$
\hat{x} = \frac{x}{\|x\|_2} = \frac{x}{\sqrt{\sum_{i=1}^{d} x_i^2 + \epsilon}}
$$

**Implementasi:**
```python
def l2norm(x, dim=-1, eps=1e-8):
    return x / (x.norm(2, dim=dim, keepdim=True) + eps)
```

**Digunakan pada:**
- `EncoderImagePrecomp` - normalisasi region features
- `GatedFusionNew` - normalisasi sebelum gating

---

## 2. Mekanisme Attention

### 2.1 Scaled Dot-Product Attention (QKV)

Formula standar attention yang digunakan dalam cross-modal fusion:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

Dimana:
- $Q$ = Query matrix $[B, L_q, d_k]$
- $K$ = Key matrix $[B, L_k, d_k]$
- $V$ = Value matrix $[B, L_k, d_v]$
- $d_k$ = dimensi key (untuk scaling)

**Implementasi:**
```python
def qkv_attention(q, k, v, dropout=None):
    d = q.size(-1)
    scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(d)
    attn = torch.softmax(scores, dim=-1)
    if dropout is not None:
        attn = dropout(attn)
    out = torch.bmm(attn, v)
    return out, attn
```

### 2.2 Summary Attention

Weighted pooling untuk mereduksi sequence menjadi single vector:

$$
\alpha_i = \text{softmax}(\text{MLP}(x_i))
$$

$$
\text{summary} = \sum_{i=1}^{L} \alpha_i \cdot x_i
$$

**Implementasi:**
```python
class SummaryAttn(nn.Module):
    def forward(self, x):
        scores = self.mlp(x).squeeze(-1)  # [B, L]
        w = torch.softmax(scores, dim=-1)  # [B, L]
        out = torch.bmm(w.unsqueeze(1), x).squeeze(1)  # [B, D]
        return out
```

---

## 3. Loss Functions

### 3.1 Mean Squared Error (MSE)

Digunakan untuk regresi VA:

$$
\mathcal{L}_{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

### 3.2 Concordance Correlation Coefficient (CCC)

Mengukur agreement antara prediksi dan ground truth:

$$
\text{CCC} = \frac{2 \rho \sigma_y \sigma_{\hat{y}}}{\sigma_y^2 + \sigma_{\hat{y}}^2 + (\mu_y - \mu_{\hat{y}})^2}
$$

Dimana:
- $\rho$ = korelasi Pearson antara $y$ dan $\hat{y}$
- $\sigma$ = standar deviasi
- $\mu$ = mean

**CCC Loss:**

$$
\mathcal{L}_{CCC} = 1 - \text{CCC}
$$

**Implementasi:**
```python
def ccc_loss(pred, target, eps=1e-8):
    pred_mean = pred.mean()
    target_mean = target.mean()
    pred_var = pred.var()
    target_var = target.var()
    covar = ((pred - pred_mean) * (target - target_mean)).mean()
    ccc = (2 * covar) / (pred_var + target_var + (pred_mean - target_mean)**2 + eps)
    return 1 - ccc
```

### 3.3 Combined CCC + MSE Loss

Loss gabungan untuk VA regression:

$$
\mathcal{L}_{total} = (1 - w)\cdot\mathcal{L}_{MSE} + w\cdot\mathcal{L}_{CCC}
$$

Default: $w = 0.5$

### 3.4 Cross-Entropy Loss

Digunakan untuk klasifikasi emosi:

$$
\mathcal{L}_{CE} = -\sum_{c=1}^{C} y_c \log(\hat{p}_c)
$$

Untuk binary classification (C=2):

$$
\mathcal{L}_{CE} = -[y \log(\hat{p}) + (1-y) \log(1-\hat{p})]
$$

---

## 4. Metrik Evaluasi

### 4.1 Accuracy

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

### 4.2 Precision

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

### 4.3 Recall (Sensitivity)

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

### 4.4 F1-Score

Harmonic mean dari Precision dan Recall:

$$
F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$

### 4.5 F1-Score Variants

**Macro F1:** Rata-rata F1 per kelas

$$
F_1^{macro} = \frac{1}{C} \sum_{c=1}^{C} F_1^{(c)}
$$

**Weighted F1:** Weighted average berdasarkan jumlah sampel per kelas

$$
F_1^{weighted} = \sum_{c=1}^{C} \frac{n_c}{N} \cdot F_1^{(c)}
$$

### 4.6 Expected Calibration Error (ECE)

Mengukur kalibrasi model (apakah confidence = accuracy):

$$
\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \cdot |\text{acc}(B_m) - \text{conf}(B_m)|
$$

Dimana:
- $B_m$ = samples dalam bin ke-$m$
- $\text{acc}(B_m)$ = accuracy dalam bin
- $\text{conf}(B_m)$ = rata-rata confidence dalam bin

**Implementasi:**
```python
def compute_ece(probs, labels, n_bins=10):
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        if mask.any():
            ece += np.abs(acc[mask].mean() - conf[mask].mean()) * mask.mean()
    return ece
```

### 4.7 ROC-AUC

Area Under the ROC Curve:

$$
\text{AUC} = \int_0^1 \text{TPR}(t) \, d\text{FPR}(t)
$$

### 4.8 Average Precision (AP)

Area Under the Precision-Recall Curve:

$$
\text{AP} = \sum_{n} (R_n - R_{n-1}) P_n
$$

---

## 5. Gating Mechanism

### Adaptive Gating dalam GatedFusionNew

Gate menentukan seberapa besar informasi cross-modal yang digunakan:

$$
g_{img} = \sigma\left(\sum_{d} \hat{v}_1 \odot \hat{f}_{v2}\right)
$$

$$
g_{txt} = \sigma\left(\sum_{d} \hat{v}_2 \odot \hat{f}_{v1}\right)
$$

Dimana:
- $\sigma$ = sigmoid function
- $\hat{v}$ = L2-normalized features
- $\hat{f}$ = fused features dengan L2 normalization
- $\odot$ = element-wise multiplication

**Fused Output:**

$$
\text{out}_{img} = \text{MLP}([v_1 ; f_{v2}]) \cdot g_{img} + v_1
$$

$$
\text{out}_{txt} = \text{MLP}([v_2 ; f_{v1}]) \cdot g_{txt} + v_2
$$

---

## 6. Dual-Branch Classification

### Weighted Logits Fusion

$$
\text{logits} = w_{img} \cdot \text{logits}_A + w_{txt} \cdot \text{logits}_B
$$

Default weights:
- $w_{img} = 0.7$ (image branch)
- $w_{txt} = 0.3$ (text branch)

### Softmax untuk Probabilitas

$$
P(y=c) = \frac{e^{z_c}}{\sum_{j=1}^{C} e^{z_j}}
$$

---

## 7. VA Projection

### Linear Projection untuk VA Features

$$
\text{VA}_{proj} = \text{ReLU}(W \cdot [v, a] + b)
$$

Dimana:
- $[v, a]$ = Valence-Arousal values (2-dim)
- $W \in \mathbb{R}^{64 \times 2}$
- Output: 64-dimensional VA features

---

## 📚 Referensi

1. Vaswani et al. (2017). Attention Is All You Need. *NeurIPS*.
2. Lin et al. (2017). Concordance correlation coefficient. *Statistics in Medicine*.
3. Guo et al. (2017). On Calibration of Modern Neural Networks. *ICML*.
