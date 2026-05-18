<!-- DOI: 10.31341/jios.XX.X.X -->
<!-- Open Access — Original Scientific Paper -->
<!-- Journal of Information and Organizational Sciences — Volume XX, Number X (20XX) -->
<!-- Journal homepage: jios.foi.hr -->

# Integrating Valence–Arousal into an Image–Text Interaction Network for Emotion Classification of Children's Drawings and Reflective Texts

**Anonymized Author(s)** *(author identities and affiliations are removed for blind review; see the separate Title Page document)*

---

## Paper Information

| **PAPER INFO** | **ABSTRACT** |
|---|---|
| **Paper history:** Received XX Month YYYY · Accepted XX Month YYYY · Published XX Month YYYY <br><br> **Citation:** Anonymized (20XX). Integrating Valence–Arousal into an Image–Text Interaction Network for Emotion Classification of Children's Drawings and Reflective Texts. *Journal of Information and Organizational Sciences*, XX(X), XX–XX. | Children's drawings paired with short reflective texts are a non-intrusive window onto a child's affective world, but most automated analyses still treat each modality independently and rely on rigid discrete labels. This study integrates a continuous Valence–Arousal (VA) signal into a modified Image–Text Interaction Network (ITIN) for binary happiness–sadness classification on the KIDO dataset (10,860 paired drawing–text samples from children aged 6–14). A RoBERTa regressor is trained on EmoBank to extract a 64-dimensional VA feature; visual regions come from an ink-based detector tailored to abstract sketches; textual context is encoded with frozen BERT plus BiGRU; a two-stage QKV cross-attention with adaptive gating fuses the modalities; and a dual-branch classifier combines image and text logits with a 0.7 / 0.3 weighting. On the held-out test set (1,632 samples) the full model attains 97.06% accuracy, F1-Macro 0.9706, AUC 0.9956, and ECE 0.0262. A six-scenario ablation shows that VA is the only single component that improves the strong baseline (+0.37 pp) and that it acts as a catalyst that lets two-stage attention, dual-branch fusion, residual connections, and SummaryAttn deliver an additional joint gain (+0.55 pp overall, a 15.8% relative reduction in error rate). The continuous VA also enables an interpretable mapping into eight Russell-style emotion labels, providing a more nuanced affective profile than a binary verdict. |

**Keywords:** affective computing, multimodal learning, image–text interaction network, valence–arousal regression, children's drawings, cross-modal attention

---

## 1. Introduction

Emotion is a complex set of synchronized changes in an organism's subsystems that arise as a response to the appraisal of a stimulus event relevant to the individual's central concerns (Scherer, 2005). In affective computing, emotion representation has gradually shifted from purely discrete categorical labels toward dimensional models such as the Valence–Arousal (VA) space, which encodes affect along continuous axes of pleasantness and activation (Boateng et al., 2022). Dimensional models are widely regarded as more expressive, since every emotion can be located along varying levels of valence and arousal (Pinto et al., 2019), which is particularly important when working with children whose affective states are complex but whose verbal channels are still limited.

Drawing has long been described as a door through which children express internal states (Driessnack, 2005); rather than producing realistic copies of the world, children portray what they feel, think, and know about it (Quaglia et al., 2015), and they can convey basic emotions through graphical cues whose sophistication grows with age (Brechet et al., 2007). Manual analysis of such drawings is, however, subjective and time-consuming, which makes AI-based interpretation a promising alternative (Khlaif et al., 2025). Çiftçi et al. (2025) recently introduced KIDO, a dataset of 10,860 scanned drawings paired with reflective texts from 5,430 students in Turkey. Their experiments show that DenseNet121 reaches an F1-score of 79.03% on images and ALBERT reaches 97.47% accuracy on texts, but the two modalities were processed independently, so the cross-modal interactions between abstract visual content and reflective narrative were never modeled jointly.

A more integrated multimodal alternative is the Image–Text Interaction Network (ITIN) of Zhu et al. (2022), which aligns affective image regions with relevant words through cross-modal alignment and adaptive gating. ITIN reaches 75.19% accuracy on MVSA-Single, outperforming strong baselines such as MVAN (Yang et al., 2021), but it was designed for discrete sentiment on social-media imagery and never integrated continuous affective intensity. Its cross-modal attention is also single-stage, so features that enter the interaction module have not undergone enough intra-modal strengthening; the two-stage attention introduced by Zhang et al. (2025) in TAG-fusion addresses this concern by splitting cross-modal interaction into intra-modal feature-strengthening and a deeper cross-modal interaction stage.

The original ITIN uses ResNet (He et al., 2016) for visual features and BERT (Devlin et al., 2019) for text. ResNet handles depth well but struggles with long-range spatial relations due to its local inductive bias (Dosovitskiy et al., 2021), whereas BERT scales quadratically with sequence length (Zhao et al., 2022). Both limitations can be mitigated by attention over bounding-box regions (Anderson et al., 2018) and by Bidirectional Gated Recurrent Units that capture two-directional context (Han et al., 2022). Combined inside a cross-modal architecture, these components support fine-grained alignment and gating that filter misaligned region–word pairs (Bin Saeed & Cha, 2025; Zhu et al., 2022). Their effectiveness, however, depends on the quality of region proposals: when textual context does not refer to the visual elements identified by the detector, alignment degrades (Anderson et al., 2018). Adding a continuous VA signal to such an architecture provides an explicit affective anchor that complements rigid discrete labels and enables distinctions that purely categorical schemes cannot express (Lee et al., 2022).

Building on these observations, this study proposes a multimodal architecture for emotion classification of children's drawings that integrates a continuous Valence–Arousal feature into a modified ITIN. The contributions are: (i) a domain-specific ink-based region detector that replaces the COCO-trained Faster R-CNN of the original ITIN; (ii) a RoBERTa-based VA regressor trained on EmoBank (Buechel & Hahn, 2017) and used to inject a continuous affective signal into the multimodal classifier; (iii) a two-stage cross-attention with adaptive gating and a dual-branch logit-level fusion that together strengthen cross-modal alignment between abstract drawings and reflective texts; and (iv) an ablation study designed to isolate the contribution of each component and to test whether the continuous VA signal acts as a catalyst that lets the remaining modules contribute jointly.

---

## 2. Related Work and Theoretical Background

In affective computing, emotion is represented either through discrete categories such as anger, fear, sadness, and joy (Ekman, 1992) or through dimensional models that place emotions on continuous bipolar axes. Russell's Circumplex Model (Boateng et al., 2022) is the most influential dimensional formulation: emotions lie in a two-dimensional plane whose axes are *valence* and *arousal*, allowing subtle gradations of affect that strictly compartmentalized schemes cannot capture (Bautista & Shin, 2025). Continuous VA prediction from text typically combines a transformer encoder with a regression head (Mendes & Martins, 2023); EmoBank (Buechel & Hahn, 2017) is a widely used English corpus that provides VAD annotations on a 1–5 continuous scale and serves as a standard benchmark.

The Image–Text Interaction Network (ITIN) of Zhu et al. (2022) aligns *fine-grained* fragments of two modalities through a region/word feature extractor (Faster R-CNN + ResNet101 for images; BERT-Base + BiGRU for text), a cross-modal alignment module, and an adaptive cross-modal gating module that softly modulates fusion intensity per region–word pair. Cross-modal attention itself is an extension of the scaled dot-product attention of Vaswani et al. (2023): the query comes from one modality while keys and values come from the other, so the model learns the fine-grained relevance between heterogeneous representations (Chen et al., 2021; Zheng et al., 2022). Textual encoders such as BERT (Devlin et al., 2019) or RoBERTa (Liu et al., 2019) produce token-level representations that can be further refined with a BiGRU (Cho et al., 2014; Yu et al., 2019), whose forward and backward passes (Bahdanau et al., 2016) capture both past and future context. Multimodal fusion strategies are commonly classified into early, late, and hybrid (Baltrušaitis et al., 2018); in dual-branch classifiers, *weighted logit fusion* combines per-branch logits with branch-specific weights (Ye, 2025) so that each modality keeps an independent decision space until the final stage.

Children's drawings have long been seen as a sensitive window onto cognition and affect (Al Saadi, 2025; Cherney et al., 2006). Affective content is conveyed through visual cues such as size and configuration (Burkitt et al., 2007), but color usage is unreliable because it is strongly modulated by personal preference (Crawford et al., 2012); reflective text therefore plays a complementary verbal role (Çiftçi et al., 2025; Moula et al., 2021), and cross-cultural studies indicate that the visual vocabulary of children's drawings is largely universal (Restoy et al., 2022). Region detection on such drawings cannot rely on standard object detectors because the content is sparse and abstract; *ink-based* detection — grayscale conversion, binarization, morphology, contour extraction, and bounding-box scoring (Lee & Yoo, 2025; Mahadevkar et al., 2024) — is more appropriate, and the bounding-box score typically combines an ink-density term and a relative-area term, $S_r = \alpha \cdot R_{\mathrm{ink}} + (1 - \alpha) \cdot \min(1.0,\ R_{\mathrm{area}} \cdot \beta)$.

---

## 3. Materials and Methods

This work follows an experimental deep-learning methodology organized around three interlocking stages: (Stage 2) development of a Valence–Arousal regressor on EmoBank, (Stage 3) construction and training of a modified ITIN that integrates the VA features on KIDO, and (Stage 4) evaluation, which combines a held-out test set with a six-scenario ablation study.

### 3.1 Datasets

The primary dataset is **KIDO** (Çiftçi et al., 2025), a public corpus of 10,860 scanned drawings paired with reflective texts collected from 5,430 elementary and middle-school students aged 6–14. Each sample is labeled either *Happiness* or *Sadness*; the publisher-provided split contains 9,228 training samples and 1,632 test samples with an exactly balanced class distribution. From the training portion, 15% (1,384 samples) is held out deterministically (`val_ratio = 0.15`, seed = 42) as a validation set, yielding 7,844 training samples (Table 1). The secondary dataset is **EmoBank** (Buechel & Hahn, 2017), an English corpus of approximately 10,000 sentences annotated on continuous Valence, Arousal, and Dominance scales (1–5); only Valence and Arousal are used here, and the standard EmoBank train/dev/test split is preserved.

**Table 1.** Final KIDO data split.

| Split | *Happiness* | *Sadness* | Total |
|---|---:|---:|---:|
| Train | 3,916 | 3,928 | 7,844 |
| Validation | 698 | 686 | 1,384 |
| Test | 816 | 816 | 1,632 |
| **Total** | **5,430** | **5,430** | **10,860** |

### 3.2 Stage 2 — Valence–Arousal Regressor

The VA regressor (Figure 1) tokenizes each reflective text with the RoBERTa tokenizer (`max_length = 128`), encodes it with RoBERTa-base, and projects the [CLS] representation through a single linear layer into a 2-dimensional output (Valence, Arousal). It is optimized with a hybrid loss $\mathcal{L} = \alpha \cdot \rho_c + (1 - \alpha) \cdot \mathrm{MSE}$ where $\rho_c$ is the Concordance Correlation Coefficient (Hutson & Yu, 2021) and $\alpha = 0.5$, so that correlation, mean shift, variance mismatch, and absolute error are penalized jointly. Training uses AdamW with learning rate 1 × 10⁻⁵, batch size 16, weight decay 0.01, linear warmup, and 10 epochs (seed = 42). The best checkpoint is selected on the EmoBank validation set by lowest total MSE (subject to a high mean CCC) and is then used to pre-compute (Valence, Arousal) for every text in KIDO, so the VA inference is never repeated during ITIN training.

**Figure 1.** VA Regressor architecture (RoBERTa-base encoder + linear regression head).

```mermaid
flowchart TB
    TXT[/"Reflective Text"/] --> TOK["AutoTokenizer<br/>(roberta-base, max_len=128)"]
    TOK --> IDS["input_ids [B, T]"]
    TOK --> MASK["attention_mask [B, T]"]
    IDS --> ROBERTA["RoBERTa-base encoder<br/>(12 layers, 768-d)"]
    MASK --> ROBERTA
    ROBERTA --> CLS["[CLS] token [B, 768]"]
    CLS --> FC["Linear 768 -> 2"]
    FC --> OUT["Valence, Arousal (1-5)"]
```

### 3.3 Stage 3 — ITIN Architecture with VA Integration

**Preprocessing.** Each drawing is processed by an *ink-based region detector* tailored to abstract sketches: BGR loading, grayscale conversion, an *auto-invert* step (if the mean intensity exceeds 127, the image is inverted so ink becomes the bright foreground), Otsu binarization, morphological closing then opening, external-contour extraction, filtering of bounding boxes smaller than `min_area = 300` px, merging of overlapping boxes (IoU ≥ 0.15), region scoring with $S_r = 0.7 \cdot R_{\mathrm{ink}} + 0.3 \cdot \min(1.0,\ R_{\mathrm{area}} \cdot 5.0)$, top-$K = 36$ selection, cropping, resizing to 224 × 224, ImageNet normalization, and ResNet50 embedding ($K \times 2048$). A separate ResNet18 over the whole 224 × 224 image yields a 512-dimensional global visual context. Texts are cleaned, lower-cased, and tokenized with BERT (`max_length = 128`); the same text is also fed to the VA regressor and its (Valence, Arousal) is projected into 64 dimensions through `Linear → ReLU → Dropout(0.1)`.

**End-to-end architecture.** The full system is shown in Figure 2 as a single end-to-end diagram. The visual path produces local region features and a global context vector. The textual path uses a frozen BERT-base followed by a BiGRU whose forward and backward states are averaged into token features and a mean-pooled text context, plus a parallel VA branch. The cross-modal fusion module — **TARGet** (**T**wo-stage **A**daptive **R**efinement **G**at**e**d cross-attention) — runs four sub-stages: **Stage 1** computes two QKV cross-modal attentions (word → region and region → word) with separate query/key projections per modality; **Stage 2** refines those alignments with another pair of QKV attentions; **Stage 3** computes adaptive gates on L2-normalized representations, $g = \sigma(\hat{v}^{\top}\hat{f})$; **Stage 4** concatenates each modality with its cross-fused counterpart and the gate, applies a residual MLP, and reduces the sequence dimension via a learned attention pooling (SummaryAttn), producing $\text{out}_{\mathrm{img}}, \text{out}_{\mathrm{txt}} \in \mathbb{R}^{1024}$. A dual-branch classifier feeds each branch with its fused vector, the corresponding modality context, and the VA features (image branch: 1024 + 512 + 64 = 1600; text branch: 1024 + 1024 + 64 = 2112), and the final logits are obtained by weighted logit fusion $0.7 \cdot \text{logits}_A + 0.3 \cdot \text{logits}_B$, where the larger weight on the visual branch reflects the role of the drawing as the primary expressive medium.

**Figure 2.** End-to-end architecture of the proposed ITIN with Valence–Arousal integration.

```mermaid
flowchart TB
    subgraph Inputs ["Input Layer"]
        IMG[/"Drawing Image"/]
        TXT[/"Reflective Text"/]
    end

    subgraph VisualPath ["Visual Path"]
        IMG --> INKDET["Ink-Based Region Detection<br/>(grayscale, auto-invert, Otsu,<br/>morphology, contour, top-K=36)"]
        INKDET --> CROPS["K Region Crops 224x224"]
        CROPS --> RES50["ResNet50 (pretrained)"]
        RES50 --> REGFEAT["Region Features [K, 2048]"]
        IMG --> RES18["ResNet18 (pretrained)"]
        RES18 --> GFEAT["Global Visual Context [B, 512]"]
    end

    subgraph TextualPath ["Textual Path"]
        TXT --> BTOK["BERT Tokenizer (max_len=128)"]
        BTOK --> BERT["BERT-base (frozen)"]
        BERT --> BIGRU["BiGRU (hidden=1024, bi)"]
        BIGRU --> TKTOK["Token Features [B, T, 1024]"]
        BIGRU --> TCTX["Text Context [B, 1024]"]
        TXT --> VAREG["VA Regressor<br/>(RoBERTa, frozen)"]
        VAREG --> VAVAL["VA Values [B, 2]"]
        VAVAL --> VAPROJ["Linear -> ReLU -> Dropout (2 -> 64)"]
        VAPROJ --> VAFEAT["VA Features [B, 64]"]
    end

    subgraph Fusion ["Two-Stage Cross-Modal Interaction (TARGet)"]
        REGFEAT --> S1A["Stage 1: First Alignment (QKV)"]
        TKTOK --> S1A
        S1A --> S2A["Stage 2: Refinement (QKV)"]
        S2A --> GATE["Stage 3: Gating (L2-norm cosine -> sigmoid)"]
        GATE --> FUSE["Stage 4: Concat + MLP + Residual + SummaryAttn"]
        FUSE --> OUTI["Fused Image [B, 1024]"]
        FUSE --> OUTT["Fused Text [B, 1024]"]
    end

    subgraph Classifier ["Dual-Branch Classifier"]
        OUTI --> BA["Branch A:<br/>[fused_img, vis_ctx, va] -> 1600"]
        GFEAT --> BA
        VAFEAT --> BA
        OUTT --> BB["Branch B:<br/>[fused_txt, txt_ctx, va] -> 2112"]
        TCTX --> BB
        VAFEAT --> BB
        BA --> WLF["Weighted Logit Fusion<br/>0.7 logits_A + 0.3 logits_B"]
        BB --> WLF
        WLF --> Y[/"Predicted Emotion<br/>(Happiness / Sadness)"/]
    end
```

In addition to the binary verdict, the continuous (Valence, Arousal) is mapped into eight Russell-style descriptive labels via an adaptive z-score discretization: $Z = (x - \mu)/\sigma$ is computed against the corpus statistics, $Z \ge 0.5$ becomes *High*, $Z \le -0.5$ becomes *Low*, and the rest *Mid*; the Cartesian product yields *Excited*, *Happy*, *Relaxed*, *Calm*, *Angry*, *Tense*, *Sad*, and *Depressed*.

The ITIN is trained with cross-entropy loss against the binary ground truth using AdamW (Loshchilov & Hutter, 2019) with `lr = 1e-4`, `batch = 16`, 29 epochs, weight decay 1e-5, dropout 0.2, frozen BERT, `embed_size = hidden_dim = 1024`, `va_proj_dim = 64`, and a `StepLR` scheduler (`step = 10`, `γ = 0.1`). Pre-computed region features (`.npz`), VA features (`.csv`), and tokenized texts are streamed through a single DataLoader. The best checkpoint is selected by highest validation accuracy and used unchanged in evaluation.

### 3.4 Stage 4 — Evaluation Protocol and Ablation

The final evaluation is performed once on the publisher-provided test split of 1,632 samples that was never seen during training or checkpoint selection. Reported metrics are accuracy, precision, recall, F1-score (per class and macro), AUC, average precision, and Expected Calibration Error (Guo et al., 2017). To isolate the contribution of each architectural change, six ablation scenarios are trained with identical hyperparameters on the same data splits (Table 2). Scenario 1 reproduces the original ITIN; Scenarios 2–5 add one component at a time on top of an ink-based detection backbone; Scenario 6 enables every component simultaneously. All experiments are run on a laptop with an Intel Core i5-11400H CPU, 16 GB of RAM, and an NVIDIA RTX 3050 Laptop GPU (4 GB VRAM), using Python 3.8+, PyTorch, Hugging Face Transformers, and OpenCV.

**Table 2.** Six ablation scenarios. Bold cells differ from Scenario 1.

| Component | S1 — Baseline | S2 — +VA | S3 — +2Stage | S4 — +DualBranch | S5 — +Res+SumAttn | S6 — Full |
|---|---|---|---|---|---|---|
| Alignment | Single-stage | Single-stage | **Two-stage QKV** | Single-stage | Single-stage | **Two-stage QKV** |
| Residual | No | No | No | No | **Yes** | **Yes** |
| Seq. reduction | Avg pool | Avg pool | Avg pool | Avg pool | **SummaryAttn** | **SummaryAttn** |
| Fusion | Feature-level | Feature-level | Feature-level | **Dual branch** | Feature-level | **Dual branch** |
| VA features | No | **Yes** | No | No | No | **Yes** |
| Region source | Faster R-CNN (m=2) | Ink-based (k=36) | Ink-based (k=36) | Ink-based (k=36) | Ink-based (k=36) | Ink-based (k=36) |
| Optimizer | Adam | Adam | Adam | Adam | Adam | **AdamW** |
| Cross-modal gating | Sigmoid | Sigmoid | **L2-norm cosine** | Sigmoid | Sigmoid | **L2-norm cosine** |
| Output | Single C | Single C | (C_img, C_txt) | Single C | Single C (SumAttn) | **(C_img, C_txt) SumAttn** |

---

## 4. Results and Discussion

### 4.1 Data and VA Regressor Performance

BERT tokenization (`max_length = 128`) produces strongly right-skewed token-length distributions on KIDO (Mean = 13.7 / 14.4 tokens for *Happiness* / *Sadness*; Figure 3); a word-cloud analysis (Figure 4) shows that *Happiness* texts are dominated by *happy*, *family*, *love*, and *friends*, while *Sadness* texts are dominated by *sad*, *upset*, *unhappy*, and *alone*. The ink-based detector yields about 7.2 active regions per drawing, with a modal value of one or two regions; zero-padded slots are excluded by an attention mask. EmoBank shows a known asymmetry that affects the regressor: Valence is broadly distributed (Std ≈ 0.98) while Arousal is concentrated near the scale midpoint (Std = 0.26), so the training signal for Arousal is much weaker than for Valence.

**Figure 3.** Token-length distribution of reflective texts (per class).

![Token-length distribution](../Dataset/Results/kido_text_length.png)

**Figure 4.** Word cloud of KIDO reflective texts after stop-word removal.

![Word cloud](../Dataset/Results/kido_wordcloud.png)

Validation MSE of the VA regressor (Figure 5) drops sharply between epochs 1 and 2 and reaches its lowest value at epoch 5, while validation CCC (Figure 6) plateaus at 0.75–0.79 for *Valence* but stays around 0.46–0.56 for *Arousal*, mirroring the EmoBank distribution gap. Epoch 5 is selected as the best checkpoint. On the EmoBank test set the regressor attains MSE = 0.0642 / 0.0731 and CCC = 0.7691 / 0.5196 for *Valence* / *Arousal* — moderate but informative agreement with no test–validation CCC gap above 0.04 on either dimension. When applied to KIDO, the regressor cleanly separates the two classes on Valence (Mean *Happiness* = 3.95 vs. Mean *Sadness* = 2.17, Cohen's d ≈ 4.53) but only marginally on Arousal (Δ = 0.14). Discretizing into the eight Russell labels yields a sharp, interpretable distribution: in *Happiness*, *Excited* (53.2%) and *Happy* (27.0%) dominate, while in *Sadness* the largest groups are *Sad* (37.4%), *Depressed* (29.1%), and *Tense* (19.1%) — a profile that no binary scheme can capture.

**Figure 5.** Per-epoch validation MSE of the VA regressor on EmoBank.

![VA regressor MSE](../Dataset/Checkpoints/va_regressor/va_training_mse.png)

**Figure 6.** Per-epoch validation CCC of the VA regressor on EmoBank.

![VA regressor CCC](../Dataset/Checkpoints/va_regressor/va_training_ccc.png)

**Figure 7.** Per-sample distribution of (Valence, Arousal) on the KIDO test set.

![VA scatter](../Dataset/Results/va_scatter.png)

### 4.2 ITIN Training and Final Evaluation

Training the ITIN for 29 epochs produces a near-monotonic loss trajectory in three phases that follow the StepLR drops at epochs 10 and 20, while validation accuracy fluctuates within a narrow 96.03–97.33% band; the highest value (97.33%) is reached at epoch 17, which becomes the final checkpoint (Figure 8). On the test set the model attains the performance reported in Table 3: 97.06% accuracy and F1-Macro 0.9706 with extremely balanced per-class behavior (only 0.0002 difference in F1). Out of 1,632 samples only 48 are misclassified (21 false negatives + 27 false positives; Figure 9). The ROC curve (Figure 10) yields AUC = 0.9956, the Precision–Recall curve (Figure 11) yields AP = 0.9957, and the reliability diagram (Figure 12) yields ECE = 0.0262 — only mildly over-confident, as is typical for deep classifiers without temperature scaling (Guo et al., 2017).

**Figure 8.** Training loss (left) and validation accuracy (right) over 29 epochs.

![ITIN training curves](../Dataset/Results/training_curves.png)

**Table 3.** Classification report on the KIDO test set (best ITIN checkpoint).

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| *Happiness* | 0.9672 | 0.9743 | 0.9707 | 816 |
| *Sadness* | 0.9741 | 0.9669 | 0.9705 | 816 |
| **Macro avg** | **0.9706** | **0.9706** | **0.9706** | **1,632** |
| **Accuracy** | | | **0.9706** | **1,632** |

**Figure 9.** Confusion matrix on the KIDO test set.

![Confusion matrix](../Dataset/Results/confusion_matrix.png)

**Figure 10.** ROC curve of the ITIN classifier (AUC = 0.9956).

![ROC curve](../Dataset/Results/roc_curve.png)

**Figure 11.** Precision–Recall curve of the ITIN classifier (AP = 0.9957).

![Precision–Recall curve](../Dataset/Results/pr_curve.png)

**Figure 12.** Reliability diagram (ECE = 0.0262).

![Reliability diagram](../Dataset/Results/calibration_curve.png)

### 4.3 Ablation Study and Qualitative Analysis

The six ablation scenarios were trained with identical hyperparameters on the same splits; their headline numbers are reported in Table 4.

**Table 4.** Ablation results on the KIDO test set.

| # | Scenario | Accuracy | F1-Macro | ECE | ΔAcc |
|---:|---|---:|---:|---:|---:|
| 1 | Baseline | 96.51% | 0.9651 | 0.0135 | — |
| 2 | + VA features | 96.88% | 0.9687 | 0.0249 | +0.37 pp |
| 3 | + Two-stage attention | 96.32% | 0.9632 | 0.0171 | −0.19 pp |
| 4 | + Dual branch | 96.51% | 0.9651 | 0.0278 | 0.00 pp |
| 5 | + Residual + SummaryAttn | 96.45% | 0.9645 | 0.0274 | −0.06 pp |
| **6** | **Full model** | **97.06%** | **0.9706** | **0.0262** | **+0.55 pp** |

Among the four single-component additions, only the VA feature improves the baseline (+0.37 pp); the others are flat or marginally below it. When all components are activated together (Scenario 6), accuracy jumps to 97.06% — +0.55 pp above the baseline, corresponding to a 15.8% relative reduction in the error rate. This is a clear *synergy effect*: components that fail individually become beneficial when the VA feature provides an explicit affective anchor around which two-stage attention, dual-branch fusion, residual, and SummaryAttn can organize cross-modal alignment.

A closer look at the (Valence, Arousal) distribution explains where the residual errors come from. Using each class's mean ± 1.5σ as a "core zone", the upper bound of *Sadness* sits at V ≈ 2.82 and the lower bound of *Happiness* at V ≈ 3.42, so samples in the band V ∈ [2.82, 3.42] fall outside the core of either class. The Arousal axis is essentially non-discriminative on KIDO, so the cross-modal layer naturally weights Valence much more heavily. A representative error gallery (Figure 13) confirms two recurring patterns: *false negatives* are dominated by *Happiness* texts whose Valence falls in or below the ambiguous band (e.g., *"We were so scared we quickly got in the car"*, V = 2.09), so the VA regressor honestly reports a strongly negative polarity that drags the classifier toward *Sadness*; *false positives* exhibit the symmetric pattern, where many *Sadness* labels are attached to drawings whose reflective text is poetic or future-oriented (e.g., *"Surely one day everyone will be happy"*, V = 3.78). The aggregate asymmetry of 27 false positives versus 21 false negatives reflects a recurring cognitive pattern in KIDO: when children feel sad, they often write about *comfort objects* or *future hopes*, producing positive lexical surfaces whose pragmatic intent is the opposite — a linguistic challenge of children's affective writing rather than a failure of the cross-modal alignment.

**Figure 13.** Error gallery showing 16 misclassified samples (8 *False Negatives* in rows 1–8 and 8 *False Positives* in rows 9–16).

![Error gallery](../Dataset/Results/error_gallery/error_gallery_grid.png)

### 4.4 Discussion

The first research question — how a VA-augmented ITIN can address the subjectivity of manual interpretation and the limitations of discrete emotion models — is answered affirmatively: the pipeline removes manual judgment entirely, and the continuous (Valence, Arousal) is also re-projected into eight Russell-style labels, so the system delivers both a binary verdict and a richer affective profile, while reaching 97.06% accuracy on a publisher-defined test set of 1,632 samples. The second research question — the effect of the continuous VA — is settled by the ablation: VA alone gives +0.37 pp and, in combination, the Full Model gains +0.55 pp (15.8% relative error reduction); qualitatively, the eight-label mapping subdivides the same *Sadness* prediction into *Depressed*, *Sad*, or *Tense*, which has direct consequences for human follow-up. The third research question — cross-modal alignment effectiveness — is supported by the synergy pattern: two-stage attention and dual-branch fusion alone do not help, but they become productive in Scenario 6 once VA provides an affective anchor; the model also relies almost exclusively on Valence and largely ignores the non-discriminative Arousal axis, illustrating that the cross-modal attention re-weights informative VA components without manual feature selection.

Compared with prior work, the proposed model reaches 97.06% accuracy on KIDO — only 0.41 pp below the strongest unimodal text baseline (ALBERT, 97.47%) of Çiftçi et al. (2025) but +18.03 pp above their best unimodal image baseline (DenseNet121, F1 = 79.03%). The fairer comparison is the +0.55 pp gain over the multimodal ITIN baseline (Scenario 1). Compared with the original ITIN of Zhu et al. (2022) on MVSA-Single (75.19% accuracy on a three-class task with very different visual content), the numbers are not directly comparable but validate that the architecture transfers successfully from natural social-media imagery to abstract children's drawings. To the best of our knowledge, this is the first published architecture that integrates continuous Valence–Arousal into an image–text interaction network specifically for children's drawings. In practice, the system can serve as an *assistive screening tool* — not a clinical diagnostic — for teachers, school counselors, and parents who already use drawing as part of their interaction with children. The small ECE (0.0262) means that confidence is well calibrated; when the model is unsure, the low confidence itself signals the need for human attention. Five limitations remain: (i) only *Happiness* and *Sadness* are covered; (ii) the dataset is culturally specific to Turkey, and cross-cultural validation is future work; (iii) the VA regressor is trained on adult English text, so a domain shift on children's writing is plausible, particularly on Arousal; (iv) the 4 GB consumer GPU limits batch size to 16 and prevents larger backbones; and (v) the model is a black box, so integrating Grad-CAM and attention visualizations is a natural next step.

---

## 5. Conclusion

This paper presented a multimodal architecture that integrates a continuous Valence–Arousal signal into an Image–Text Interaction Network for binary happiness–sadness classification of children's drawings paired with reflective texts. A RoBERTa regressor trained on EmoBank produces a 64-dimensional VA feature that is injected into a modified ITIN combining ink-based region detection, BERT + BiGRU text encoding, two-stage QKV cross-attention with adaptive gating, residual fusion with SummaryAttn pooling, and a dual-branch logit-level classifier. On the KIDO test set the full model reaches 97.06% accuracy, F1-Macro 0.9706, AUC 0.9956, and ECE 0.0262 — a 15.8% relative reduction in the error rate of an already strong baseline. The ablation demonstrates that VA is the only single addition that improves the baseline (+0.37 pp) and that it acts as a catalyst for the rest of the architecture, which becomes beneficial only when combined with this affective anchor. The continuous VA also yields an interpretable mapping into eight Russell-style descriptive labels, giving practitioners a richer affective profile than any purely discrete model can produce. Three directions follow naturally: replacing the fixed kernel sizes of the ink-based detector with stroke-thickness estimates from a distance transform; domain-adapting the VA regressor with a small number of psychologist-annotated reflective texts from children; and integrating explainability (Grad-CAM heatmaps over drawings, attention visualizations over texts) so that teachers and counselors can see *why* each prediction was made.

---

## References

Anderson, P., He, X., Buehler, C., Teney, D., Johnson, M., Gould, S., & Zhang, L. (2018). Bottom-up and top-down attention for image captioning and visual question answering. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 6077–6086). https://doi.org/10.1109/CVPR.2018.00636

Al Saadi, N. (2025). Children's drawings: An expression of the psychological states experienced by the child. *Open Journal of Social Sciences*, *13*(10), 705–717. https://doi.org/10.4236/jss.2025.1310040

Bahdanau, D., Cho, K., & Bengio, Y. (2016). Neural machine translation by jointly learning to align and translate. In *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1409.0473

Baltrušaitis, T., Ahuja, C., & Morency, L.-P. (2018). Multimodal machine learning: A survey and taxonomy. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, *41*(2), 423–443. https://doi.org/10.1109/TPAMI.2018.2798607

Bautista, J. L., & Shin, H. S. (2025). Speech emotion recognition model based on joint modeling of discrete and dimensional emotion representation. *Applied Sciences*, *15*(2), 623. https://doi.org/10.3390/app15020623

Bin Saeed, Q., & Cha, Y. (2025). Multi-modal deep-attention-BiLSTM based early detection of mental health issues using social media posts. *Scientific Reports*, *15*(1), 35152. https://doi.org/10.1038/s41598-025-19141-0

Boateng, G., Santhanam, P., Fleisch, E., Lüscher, J., Pauly, T., Scholz, U., Bodenmann, G., & Kowatsch, T. (2022). "Are you okay, honey?": Recognizing emotions among couples managing diabetes in daily life using multimodal real-world smartwatch data. *arXiv*. https://doi.org/10.48550/arXiv.2208.08909

Brechet, C., Picard, D., & Baldy, R. (2007). Expression des émotions dans le dessin d'un homme chez l'enfant de 5 à 11 ans. *Canadian Journal of Experimental Psychology*, *61*(2), 142–153. https://doi.org/10.1037/cjep2007015

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. In *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 2, Short Papers* (pp. 578–585). https://aclanthology.org/E17-2092/

Burkitt, E., Barrett, M., & Davis, A. (2007). Effects of different emotion terms on the size and colour of children's drawings. *International Journal of Art Therapy*, *14*(2), 74–84. https://doi.org/10.1080/17454830701529567

Chen, Y., Yuan, J., Zhao, L., Luo, R., Davis, L., & Metaxas, D. N. (2021). More than just attention: Learning cross-modal attentions with contrastive constraints. *arXiv*. https://doi.org/10.48550/arXiv.2105.09597

Cherney, I. D., Seiwert, C. S., Tara, M. D., & Flichtbeil, J. D. (2006). Children's drawings: A mirror to their minds. *Educational Psychology*, *26*(1), 127–142. https://doi.org/10.1080/01443410500344167

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734). https://doi.org/10.3115/v1/D14-1179

Çiftçi, S., Karci, H., Karaca, N., Söylemez, B., & Koçakoğlu, H. (2025). Emotion analysis of children's drawings. *IEEE Access*, *13*, 159730–159748. https://doi.org/10.1109/ACCESS.2025.3606359

Crawford, E., Gross, J., Patterson, T., & Hayne, H. (2012). Does children's colour use reflect the emotional content of their drawings? *Infant and Child Development*, *21*(2), 198–215. https://doi.org/10.1002/icd.742

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics* (pp. 4171–4186). https://doi.org/10.18653/v1/N19-1423

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16×16 words: Transformers for image recognition at scale. *arXiv*. https://doi.org/10.48550/arXiv.2010.11929

Driessnack, M. (2005). Children's drawings as facilitators of communication: A meta-analysis. *Journal of Pediatric Nursing*, *20*(6), 415–423. https://doi.org/10.1016/j.pedn.2005.03.011

Ekman, P. (1992). An argument for basic emotions. *Cognition & Emotion*, *6*(3–4), 169–200. https://doi.org/10.1080/02699939208411068

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning* (Vol. 70, pp. 1321–1330). https://proceedings.mlr.press/v70/guo17a.html

Han, D., Tohti, T., & Hamdulla, A. (2022). Attention-based transformer-BiGRU for question classification. *Information*, *13*(5), 214. https://doi.org/10.3390/info13050214

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90

Hutson, A. D., & Yu, H. (2021). A robust permutation test for the concordance correlation coefficient. *Pharmaceutical Statistics*, *20*(4), 696–709. https://doi.org/10.1002/pst.2101

Khlaif, A. I., Naceur, M. S., & Kherallah, M. (2025). AI-driven classification of children's drawings for pediatric psychological evaluation: An ensemble deep learning approach. *Journal of Robotics and Control*, *6*(1), 124–139. https://doi.org/10.18196/jrc.v6i1.23302

Lee, L.-H., Li, J.-H., & Yu, L.-C. (2022). Chinese EmoBank: Building valence-arousal resources for dimensional sentiment analysis. *ACM Transactions on Asian and Low-Resource Language Information Processing*, *21*(4), Article 65, 1–18. https://doi.org/10.1145/3489141

Lee, T.-G., & Yoo, J.-H. (2025). Interpretable autism screening via object-based analysis of child-drawn sketches. *IEEE Access*, *13*, 211138–211148. https://doi.org/10.1109/ACCESS.2025.3642950

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv*. https://doi.org/10.48550/arXiv.1907.11692

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In *7th International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1711.05101

Mahadevkar, S., Patil, S., & Kotecha, K. (2024). Enhancement of handwritten text recognition using AI-based hybrid approach. *MethodsX*, *12*, 102654. https://doi.org/10.1016/j.mex.2024.102654

Mendes, G. A., & Martins, B. (2023). Quantifying valence and arousal in text with multilingual pre-trained transformers. In J. Kamps et al. (Eds.), *Advances in Information Retrieval (ECIR 2023)* (Lecture Notes in Computer Science, Vol. 13980). Springer. https://doi.org/10.1007/978-3-031-28244-7_6

Moula, Z., Walshe, N., & Lee, E. (2021). Making nature explicit in children's drawings of wellbeing and happy spaces. *Child Indicators Research*, *14*(4), 1653–1675. https://doi.org/10.1007/s12187-021-09811-6

Pinto, J., Fred, A., & Silva, H. P. (2019). Biosignal-based multimodal emotion recognition in a valence-arousal affective framework applied to immersive video visualization. In *2019 41st Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC)* (pp. 3577–3583). https://doi.org/10.1109/EMBC.2019.8856950

Quaglia, R., Longobardi, C., Iotti, N. O., & Prino, L. E. (2015). A new theory on children's drawings: Analyzing the role of emotion and movement in graphical development. *Infant Behavior and Development*, *39*, 81–91. https://doi.org/10.1016/j.infbeh.2015.02.009

Restoy, S., Martinet, L., Sueur, C., & Pelé, M. (2022). Draw yourself: How culture influences drawings by children between the ages of two and fifteen. *Frontiers in Psychology*, *13*, Article 940617. https://doi.org/10.3389/fpsyg.2022.940617

Scherer, K. R. (2005). What are emotions? And how can they be measured? *Social Science Information*, *44*(4), 695–729. https://doi.org/10.1177/0539018405058216

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2023). Attention is all you need. *arXiv*. https://doi.org/10.48550/arXiv.1706.03762

Yang, X., Feng, S., Wang, D., & Zhang, Y. (2021). Image-text multimodal emotion classification via multi-view attentional network. *IEEE Transactions on Multimedia*, *23*, 4014–4026. https://doi.org/10.1109/TMM.2020.3035277

Ye, L. (2025). Sentiment analysis using multi-modal fusion: A weighted integration of BERT, ResNet, and CNN. *Informatica*, *49*(24). https://doi.org/10.31449/inf.v49i24.8315

Yu, Q., Zhao, H., & Wang, Z. (2019). Attention-based bidirectional gated recurrent unit neural networks for sentiment analysis. In *Proceedings of the 2nd International Conference on Artificial Intelligence and Pattern Recognition* (pp. 116–119). https://doi.org/10.1145/3357254.3357262

Zhang, Z., Wang, W., Zhu, L., & Tang, Z. (2025). TAG-fusion: Two-stage attention guided multi-modal fusion network for semantic segmentation. *Digital Signal Processing*, *156*(Part A), 104807. https://doi.org/10.1016/j.dsp.2024.104807

Zhao, J., Wang, Y., Bao, J., Wu, Y., & He, X. (2022). Fine- and coarse-granularity hybrid self-attention for efficient BERT. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)* (pp. 4811–4820). https://doi.org/10.18653/v1/2022.acl-long.330

Zheng, F., Li, W., Wang, X., Wang, L., Zhang, X., & Zhang, H. (2022). A cross-attention mechanism based on regional-level semantic features of images for cross-modal text–image retrieval in remote sensing. *Applied Sciences*, *12*(23), 12221. https://doi.org/10.3390/app122312221

Zhu, T., Li, L., Yang, J., Zhao, S., Liu, H., & Qian, J. (2022). Multimodal sentiment analysis with image–text interaction network. *IEEE Transactions on Multimedia*, *25*, 3375–3387. https://doi.org/10.1109/TMM.2022.3160060

