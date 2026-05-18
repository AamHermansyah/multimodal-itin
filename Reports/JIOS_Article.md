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
| **Paper history:** Received XX Month YYYY · Accepted XX Month YYYY · Published XX Month YYYY <br><br> **Citation:** Anonymized (20XX). Integrating Valence–Arousal into an Image–Text Interaction Network for Emotion Classification of Children's Drawings and Reflective Texts. *Journal of Information and Organizational Sciences*, XX(X), XX–XX. | This study proposes a multimodal architecture that integrates a continuous Valence–Arousal (VA) signal into a modified Image–Text Interaction Network (ITIN) for happiness–sadness classification of children's drawings paired with reflective texts. On the KIDO dataset (10,860 samples, ages 6–14), a RoBERTa-based regressor trained on EmoBank extracts a 64-dimensional VA feature from each text. An ink-based region detector replaces the conventional Faster R-CNN to handle sparse, abstract sketches, while frozen BERT plus BiGRU encodes text. Two-stage QKV cross-attention with adaptive gating fuses the modalities, and a dual-branch classifier combines image and text logits (0.7/0.3 weighting). The full model achieves 97.06% accuracy, F1-Macro 0.9706, and ECE 0.0262 on 1,632 held-out samples. A six-scenario ablation study reveals that VA is the only single addition improving the baseline (+0.37 pp) and acts as a catalyst enabling the remaining components to deliver a joint gain of +0.55 pp (15.8% relative error reduction). The continuous VA coordinates are further mapped into eight Russell-style emotion labels, offering practitioners a richer affective profile than a binary verdict alone. Future work will focus on adaptive stroke-aware region detection, domain adaptation of the VA regressor to children's writing, and integrating Grad-CAM and attention visualizations for model explainability. |

**Keywords:** affective computing, multimodal learning, image–text interaction network, valence–arousal regression, children's drawings, cross-modal attention, ablation study

---

## 1. Introduction

Emotion is a complex set of synchronized changes in an organism's subsystems that arise as a response to the appraisal of a stimulus event relevant to the individual's central concerns (Scherer, 2005). In affective computing, the way emotion is represented has gradually shifted from purely discrete categorical labels toward dimensional models such as the Valence–Arousal (VA) space, which encodes affect along a continuous axis of pleasantness and activation (Boateng et al., 2022). Dimensional models are widely regarded as more expressive than purely categorical ones because every emotion can be located along varying levels of valence and arousal (Pinto et al., 2019). Such expressiveness is particularly important when working with children, whose affective states are complex but whose verbal communication channels are still limited.

There is a growing interest in using drawing as a channel through which children can express internal states and mental representations, with drawings often described as a door that invites deeper access to the child's world (Driessnack, 2005). Through scribbles and sketches, children do not merely produce realistic copies of the external world; instead, they portray what they feel, think, and know about the surrounding reality (Quaglia et al., 2015). Several studies have shown that children can convey basic emotions through graphical cues in human-figure drawings and that this ability becomes more sophisticated with age (Brechet et al., 2007). The traditional analysis of such drawings by trained professionals, however, is subjective and time-consuming, which makes the application of artificial intelligence to drawing interpretation a promising alternative (Khlaif et al., 2025). The main technical challenge is how to extract meaningful affective signals from highly abstract visual elements in an objective and efficient manner.

Çiftçi et al. (2025) recently introduced KIDO, a dataset that contains 10,860 scanned drawings from 5,430 students in Turkey together with each student's short reflective text; their experiments showed that DenseNet121 reached an F1-score of 79.03% on the visual modality and ALBERT reached 97.47% accuracy on the textual modality, but the two modalities were processed independently, so the cross-modal interactions between the abstract visual content and the reflective narrative were never modeled jointly. A more integrated alternative is the Image–Text Interaction Network (ITIN) of Zhu et al. (2022), which aligns affective image regions with relevant words through cross-modal alignment and adaptive gating and reaches 75.19% accuracy on MVSA-Single, outperforming strong baselines such as MVAN (Yang et al., 2021); ITIN, however, was designed for discrete sentiment on social-media imagery and never integrated continuous affective intensity, leaving the dimensional structure of emotion unexploited.

The original ITIN also has two further limitations. First, its cross-modal attention is single-stage, so features that enter the interaction module have not undergone enough intra-modal strengthening; the two-stage attention introduced by Zhang et al. (2025) in TAG-fusion addresses this concern by splitting cross-modal interaction into intra-modal feature strengthening and a deeper cross-modal interaction stage. Second, its visual encoder (ResNet; He et al., 2016) struggles with long-range spatial relations due to its local inductive bias (Dosovitskiy et al., 2021), while BERT (Devlin et al., 2019) scales quadratically with sequence length (Zhao et al., 2022); these limitations can be mitigated by attention over bounding-box regions (Anderson et al., 2018) and by Bidirectional Gated Recurrent Units that capture two-directional context (Han et al., 2022). Combined inside a cross-modal architecture, such components support fine-grained alignment and gating that filter misaligned region–word pairs (Bin Saeed & Cha, 2025; Zhu et al., 2022), but their effectiveness still depends on the quality of region proposals (Anderson et al., 2018), so adding a continuous Valence–Arousal signal becomes appealing as an explicit affective anchor that complements rigid discrete labels and enables distinctions that purely categorical schemes cannot express (Lee et al., 2022).

Building on these observations, this study proposes a multimodal architecture for emotion classification of children's drawings that integrates a continuous Valence–Arousal feature into a modified ITIN. The novelty lies in jointly leveraging three sources of information: visual features from the drawing, textual features from the child's reflection, and a learned VA representation that enriches the multimodal context. The contributions of this paper are: (i) an end-to-end multimodal pipeline tailored to abstract children's drawings, including a domain-specific ink-based region detector that replaces the COCO-trained Faster R-CNN of the original ITIN; (ii) a RoBERTa-based VA regressor trained on EmoBank (Buechel & Hahn, 2017) and used to inject a continuous affective signal into the multimodal classifier; (iii) a two-stage cross-attention with adaptive gating and a dual-branch logit-level fusion that together strengthen cross-modal alignment between abstract drawings and reflective texts; and (iv) an ablation study designed to isolate the contribution of each component and to test whether the continuous VA signal acts as a catalyst that lets the remaining modules contribute jointly.

---

## 2. Related Work and Theoretical Background

### 2.1 Russell's Circumplex Model and Valence–Arousal Regression

In affective computing, emotion is typically represented either through discrete categories such as anger, fear, sadness, joy, disgust, and surprise (Ekman, 1992), or through dimensional models that place emotions on continuous bipolar axes. Russell's Circumplex Model (Boateng et al., 2022) is one of the most influential dimensional formulations: emotions are located in a two-dimensional plane whose horizontal axis is *valence* (pleasantness vs. unpleasantness) and whose vertical axis is *arousal* (activation level). The strength of this representation lies in its ability to capture subtle gradations of affect — emotions are not strictly compartmentalized but distributed over a continuous space (Bautista & Shin, 2025).

Continuous VA prediction from text typically combines a transformer-based language encoder with a regression head (Mendes & Martins, 2023). The encoder produces a contextual representation of each input sentence, the regression head projects that representation into a two-dimensional output, and the model is trained to minimize a distance- or correlation-based loss. EmoBank (Buechel & Hahn, 2017) is a widely used English corpus that provides VAD (Valence, Arousal, Dominance) annotations on a continuous 1–5 scale and has become a standard benchmark for sentence-level dimensional regression.

### 2.2 The Image–Text Interaction Network (ITIN)

Zhu et al. (2022) introduced the Image–Text Interaction Network (ITIN) to model the relation between affective image regions and the words that describe them. Unlike conventional multimodal architectures that combine global features only, ITIN aligns *fine-grained* fragments of the two modalities through three core blocks: (i) a region/word feature extractor based on Faster R-CNN with a ResNet101 backbone for the image side and BERT-Base + BiGRU for the text side; (ii) a cross-modal alignment module that uses cross-modal attention to produce a region–word affinity matrix; and (iii) an adaptive cross-modal gating module that uses a soft gate to modulate fusion intensity for each region–word pair. A separate visual context branch (ResNet18) and a textual context branch (mean of word embeddings) are fused with the local interaction features through a late integration step before the final classifier. ITIN attains 75.19% accuracy on MVSA-Single, outperforming the multi-view attention baseline MVAN (Yang et al., 2021) and several other competitive models.

### 2.3 Cross-Modal Attention, Multimodal Fusion, and BiGRU

Cross-modal attention is an extension of the scaled dot-product attention introduced by Vaswani et al. (2023). In its uni-modal form, attention scores are computed as in Equation 1, where $Q$, $K$, and $V$ all come from the same sequence:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V \tag{1}$$

In the cross-modal variant of Equation 1, however, $Q$ originates from one modality (e.g., text), while $K$ and $V$ come from the other (e.g., visual region features), so the model learns the fine-grained relevance between heterogeneous representations (Chen et al., 2021; Zheng et al., 2022). On the textual side, contextual encoders such as BERT (Devlin et al., 2019) or its more carefully optimized successor RoBERTa (Liu et al., 2019) produce token-level representations that can be further refined with a BiGRU (Cho et al., 2014; Yu et al., 2019), which uses *forward* and *backward* GRU passes (Bahdanau et al., 2016) to encode both past and future context for every token.

Multimodal fusion strategies are commonly classified into early, late, and hybrid fusion (Baltrušaitis et al., 2018). Early fusion concatenates raw features, late fusion combines decisions or logits, and hybrid fusion mixes both. In dual-branch classifiers, *weighted logit fusion* combines logits from different modality branches with branch-specific weights as in Equation 2, allowing each modality to retain an independent decision space until the final stage (Ye, 2025):

$$\text{logits}_{\mathrm{final}} = w_A \cdot \text{logits}_A + w_B \cdot \text{logits}_B \tag{2}$$

### 2.4 Children's Drawings as an Affective Modality and Region Detection

Children's drawings have long been considered a sensitive non-invasive window onto their cognitive and affective lives (Al Saadi, 2025; Cherney et al., 2006). Affective content in drawings is conveyed through visual cues such as size, configuration, and color (Burkitt et al., 2007), although color usage is unreliable because it is strongly modulated by personal preference (Crawford et al., 2012). Reflective text accompanying a drawing therefore provides a complementary verbal channel that helps disambiguate the abstract visual content (Çiftçi et al., 2025; Moula et al., 2021). Because cross-cultural studies show that the visual vocabulary of children's drawings is largely universal (Restoy et al., 2022), a dataset collected in one country can still be a meaningful basis for analysis elsewhere.

Region detection on children's drawings cannot rely on standard object detectors because the content is sparse, abstract, and often non-figurative. Lee and Yoo (2025) and Mahadevkar et al. (2024) demonstrated that *ink-based* region detection — based on grayscale conversion, binarization, morphological operations, contour extraction, and bounding-box scoring — is more appropriate for this domain than COCO-trained detectors. The bounding-box score, defined in Equation 3, combines an ink-density term and a relative-area term to ensure that only regions containing actual ink contribute to the visual representation:

$$S_r = \alpha \cdot R_{\mathrm{ink}} + (1 - \alpha) \cdot \min(1.0,\ R_{\mathrm{area}} \cdot \beta) \tag{3}$$

---

## 3. Materials and Methods

This work follows an experimental deep-learning methodology and is organized around three interlocking stages: (Stage 2) development of a Valence–Arousal regressor on EmoBank, (Stage 3) construction and training of a modified ITIN that integrates the VA features on KIDO, and (Stage 4) evaluation, which combines a held-out test set with a six-scenario ablation study. A preliminary stage of literature study and dataset collection is summarized below for completeness, but it does not introduce any new methodological component.

### 3.1 Datasets

The primary dataset is **KIDO** (Çiftçi et al., 2025), a public corpus of 10,860 scanned drawings paired with reflective texts collected from 5,430 elementary and middle-school students aged 6–14. Each sample is labeled either as *Happiness* or *Sadness*, and the publisher-provided split contains 9,228 training samples and 1,632 test samples with an exactly balanced class distribution. From the training portion, 15% (1,384 samples) is held out deterministically (`val_ratio = 0.15`, seed = 42) as a validation set, yielding 7,844 training samples (Train: 3,916 *Happiness* + 3,928 *Sadness*; Validation: 698 *Happiness* + 686 *Sadness*; Test: 816 *Happiness* + 816 *Sadness*).

The secondary dataset is **EmoBank** (Buechel & Hahn, 2017), an English corpus of approximately 10,000 sentences annotated on the continuous Valence, Arousal, and Dominance scales (1–5). Only the Valence and Arousal dimensions are used here because Russell's Circumplex Model is two-dimensional. The standard EmoBank train/dev/test split is preserved.

### 3.2 Stage 2 — Valence–Arousal Regressor

The VA regressor predicts a continuous (Valence, Arousal) pair for each reflective text and is trained before the ITIN, because its output later becomes an input feature for Stage 3. The architecture is illustrated in Figure 1.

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
    FC --> OUT["[B, 2]"]
    OUT --> VAL["Valence (1-5)"]
    OUT --> ARO["Arousal (1-5)"]
```

The text is tokenized with the RoBERTa tokenizer (`max_length = 128`) and encoded by RoBERTa-base. The contextualized representation of the [CLS] token is projected by a single linear layer into a two-dimensional output that corresponds to Valence and Arousal. The regressor is optimized with the hybrid loss in Equation 4, which combines the Concordance Correlation Coefficient (CCC) and the Mean Squared Error (MSE), defined in Equations 5 and 6 respectively:

$$\mathcal{L} = \alpha \cdot \rho_c + (1 - \alpha) \cdot \text{MSE} \tag{4}$$

$$\rho_c = \frac{2 \rho \sigma_x \sigma_y}{\sigma_x^2 + \sigma_y^2 + (\mu_x - \mu_y)^2} \tag{5}$$

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 \tag{6}$$

In Equation 4 we set $\alpha = 0.5$. The CCC term in Equation 5 simultaneously penalizes correlation, mean shift, and variance mismatch (Hutson & Yu, 2021), while the MSE term in Equation 6 — where $y_i$ is the ground-truth value and $\hat{y}_i$ the model prediction for the $i$-th sample, summed over $n$ training samples — penalizes absolute error. The regressor is fine-tuned from RoBERTa-base for 10 epochs with the AdamW optimizer at a learning rate of 1 × 10⁻⁵, weight decay of 0.01, batch size of 16, and a linear warmup schedule. Labels are kept on the original 1–5 scale without normalization, and all random components are seeded at 42 for reproducibility.

The best checkpoint is selected on the EmoBank validation set using the lowest total MSE (subject to a high mean CCC). After training, the best checkpoint is used to predict (Valence, Arousal) for every reflective text in KIDO, producing two CSV files (`va_train.csv` with 9,228 rows and `va_test.csv` with 1,632 rows). These pre-computed VA values are consumed by the ITIN in Stage 3, so the VA inference is never repeated during ITIN training.

### 3.3 Stage 3 — ITIN Architecture with VA Integration

#### 3.3.1 Preprocessing of Images and Texts

Each drawing is preprocessed by an *ink-based region detector* tailored to abstract children's sketches. The pipeline first loads the image in BGR, converts it to grayscale, applies an *auto-invert* step (if the mean intensity is greater than 127, the image is inverted so that ink becomes the bright foreground), binarizes it with Otsu thresholding, and runs a sequence of morphological closing and opening operations to repair broken strokes and remove isolated noise. External contours are then identified with `cv2.findContours(..., RETR_EXTERNAL)`, bounding boxes smaller than `min_area = 300` pixels are discarded, and overlapping boxes are merged with an IoU threshold of 0.15. Each remaining region is scored by Equation 3 with $\alpha = 0.7$ and $\beta = 5.0$.

The top $K = 36$ regions are kept, each region is cropped from the original image, resized to 224 × 224, normalized with ImageNet statistics, and embedded with a pre-trained ResNet50 to produce a $K \times 2048$ region feature tensor. A separate ResNet18 backbone, applied to the entire 224 × 224 normalized image, produces a 512-dimensional global visual context.

Texts are cleaned, lower-cased, tokenized with BERT (`max_length = 128`), and converted into `input_ids`, `attention_mask`, and `token_type_ids` tensors. The reflective text is also fed in parallel to the previously trained VA regressor to obtain its (Valence, Arousal) coordinates, which are then projected into a 64-dimensional VA feature through a `Linear → ReLU → Dropout(0.1)` block.

#### 3.3.2 End-to-End Architecture

The full ITIN system, including the VA branch and the dual-branch classifier, is shown in Figure 2. The diagram consolidates the previously fragmented architecture views from the original work into a single end-to-end picture, while the VA regressor is kept as a separate module (Figure 1) because it is a self-contained component.

**Figure 2.** End-to-end architecture of the proposed ITIN with Valence–Arousal integration. Region detection, BERT + BiGRU encoding, VA fusion, two-stage cross-modal interaction, and dual-branch classification are shown in a single diagram.

```mermaid
flowchart TB
    subgraph Inputs ["Input Layer"]
        IMG[/"Drawing Image"/]
        TXT[/"Reflective Text"/]
    end

    subgraph VisualPath ["Visual Path"]
        IMG --> INKDET["Ink-Based Region Detection<br/>(grayscale, auto-invert, Otsu,<br/>morphology, contour, top-K=36)"]
        INKDET --> CROPS["K Region Crops 224x224<br/>+ ImageNet Normalization"]
        CROPS --> RES50["ResNet50 (pretrained)"]
        RES50 --> REGFEAT["Region Features [K, 2048]"]
        IMG --> RES18["ResNet18 (pretrained)"]
        RES18 --> GFEAT["Global Visual Context [B, 512]"]
    end

    subgraph TextualPath ["Textual Path"]
        TXT --> BTOK["BERT Tokenizer (max_len=128)"]
        BTOK --> BERT["BERT-base (frozen)"]
        BERT --> HID["[B, T, 768]"]
        HID --> DROP["Dropout"]
        DROP --> BIGRU["BiGRU (hidden=1024, bi)"]
        BIGRU --> TKTOK["Token Features [B, T, 1024]"]
        BIGRU --> TCTX["Text Context [B, 1024]<br/>(mean pooling)"]
        TXT --> VAREG["VA Regressor<br/>(RoBERTa, frozen)"]
        VAREG --> VAVAL["VA Values [B, 2]"]
        VAVAL --> VAPROJ["Linear -> ReLU -> Dropout<br/>(2 -> 64)"]
        VAPROJ --> VAFEAT["VA Features [B, 64]"]
    end

    subgraph Fusion ["Two-Stage Cross-Modal Interaction (TARGet)"]
        REGFEAT --> S1A["Stage 1: First Alignment<br/>(QKV: word->region & region->word)"]
        TKTOK --> S1A
        S1A --> S2A["Stage 2: Refinement<br/>(QKV on weighted features)"]
        S2A --> GATE["Stage 3: Gating<br/>(L2-norm cosine -> sigmoid)"]
        REGFEAT --> GATE
        TKTOK --> GATE
        GATE --> FUSE["Stage 4: Concat + MLP + Residual<br/>+ SummaryAttn"]
        FUSE --> OUTI["Fused Image [B, 1024]"]
        FUSE --> OUTT["Fused Text [B, 1024]"]
    end

    subgraph Classifier ["Dual-Branch Classifier"]
        OUTI --> BA["Branch A:<br/>[fused_img, vis_ctx, va]<br/>1024 + 512 + 64 = 1600"]
        GFEAT --> BA
        VAFEAT --> BA
        OUTT --> BB["Branch B:<br/>[fused_txt, txt_ctx, va]<br/>1024 + 1024 + 64 = 2112"]
        TCTX --> BB
        VAFEAT --> BB
        BA --> WLF["Weighted Logit Fusion<br/>0.7 x logits_A + 0.3 x logits_B"]
        BB --> WLF
        WLF --> Y[/"Predicted Emotion<br/>(Happiness / Sadness)"/]
    end
```

The visual path produces both local region features and a global context vector. The textual path uses a frozen BERT-base followed by a BiGRU whose forward and backward states are averaged to produce token features and a mean-pooled text context. In parallel, the same reflective text is fed into the previously trained VA regressor; its 2-dimensional output is projected into a 64-dimensional VA feature.

The cross-modal fusion module — **TARGet** (**T**wo-stage **A**daptive **R**efinement **G**at**e**d cross-attention) — implements four sub-stages. **Stage 1** computes two QKV cross-modal attentions with separate query/key projections per modality, producing $\text{weighted}_v^1$ (word → region) and $\text{weighted}_v^2$ (region → word). **Stage 2** refines those alignments with another pair of QKV attentions on the weighted features. **Stage 3** applies adaptive gates on L2-normalized representations as in Equation 7 to produce two gated outputs. The original region features are gated by their alignment with the refined token features, yielding $\mathbf{f}^{r{\leftarrow}w}$, while symmetrically the token features are gated by their alignment with the refined region features, yielding $\mathbf{f}^{w{\leftarrow}r}$. Each gate suppresses misaligned region–word pairs and amplifies well-aligned ones before the final fusion in Stage 4.

$$g = \sigma\!\left(\hat{v}^{\top} \hat{f}\right) \tag{7}$$

In Equation 7, $\hat{v}$ and $\hat{f}$ denote the L2-normalized vectors of one modality and the refined cross-fused counterpart. **Stage 4** concatenates each modality with its cross-fused counterpart and the gate, applies a residual MLP, and reduces the sequence dimension via a learned attention pooling (SummaryAttn) into two fixed-size vectors $\text{out}_{\mathrm{img}}$ and $\text{out}_{\mathrm{txt}} \in \mathbb{R}^{1024}$.

The dual-branch classifier feeds Branch A (image) with the concatenation of the fused image vector (1,024-d), the ResNet18 global visual context (512-d), and the VA features (64-d), yielding a 1,600-dimensional input; Branch B (text) concatenates the fused text vector (1,024-d), the mean-pooled text context (1,024-d), and the same VA features (64-d), yielding a 2,112-dimensional input. The final logits follow Equation 2 with $w_A = 0.7$ and $w_B = 0.3$, where the higher weight on the visual branch reflects the role of the drawing as the primary expressive medium for children.

In addition to the binary verdict, the continuous (Valence, Arousal) coordinates are mapped into eight Russell-style descriptive labels using an adaptive z-score discretization. For every test sample, $Z$ is computed against the corpus statistics as in Equation 8:

$$Z = \frac{x - \mu}{\sigma} \tag{8}$$

Based on Equation 8, values with $Z \ge 0.5$ are labeled *High*, values with $Z \le -0.5$ are *Low*, and the remainder are *Mid*. The Cartesian product of the two axes then yields the eight labels in Table 1.

**Table 1.** Mapping from continuous (Valence, Arousal) levels to eight descriptive labels.

| Valence | Arousal | Label |
|---|---|---|
| High | High | Excited |
| High | Mid | Happy |
| High | Low | Relaxed |
| Mid | High | Angry |
| Mid | Low | Calm |
| Low | High | Tense |
| Low | Mid | Sad |
| Low | Low | Depressed |

#### 3.3.3 ITIN Training

The ITIN is trained with cross-entropy loss against the binary ground truth (`Happiness = 0`, `Sadness = 1`) using AdamW (Loshchilov & Hutter, 2019) and a `StepLR` scheduler (`step = 10`, `γ = 0.1`). Pre-computed region features (`.npz`), VA features (`.csv`), and tokenized texts are streamed through a single DataLoader so that the multimodal triple is consumed jointly at every step. The model is trained for 29 epochs with a learning rate of 1 × 10⁻⁴, weight decay of 1 × 10⁻⁵, batch size of 16, dropout of 0.2, and a validation ratio of 0.15. The region count is set to $K = 36$ with an image feature dimensionality of 2,048, an embedding and hidden size of 1,024, and a VA projection dimensionality of 64. BERT is kept frozen throughout training, and all random components are seeded at 42 for reproducibility.

The best checkpoint (`itin_best.pt`) is selected by the highest validation accuracy and is then used unchanged in Stage 4 evaluation.

### 3.4 Stage 4 — Evaluation Protocol and Ablation Study

The final evaluation is performed once on the publisher-provided test split of 1,632 samples that was never seen during training or checkpoint selection. The metrics are accuracy, precision, recall, F1-score (per class and macro-averaged), and Expected Calibration Error (ECE) (Guo et al., 2017) for the classifier; CCC (Hutson & Yu, 2021) and MSE for the VA regressor. Calibration is reported through a per-bin calibration bar chart, and qualitative analyses include a confusion matrix, scatter plots of (Valence, Arousal), and an error gallery.

To isolate the contribution of each architectural change, six ablation scenarios are trained with identical hyperparameters (29 epochs, batch 16, lr = 1e-4, weight decay = 1e-5, dropout = 0.2, frozen BERT, seed = 42) on the same data splits (Table 2). Scenario 1 reproduces the original ITIN on KIDO; Scenarios 2–5 add one component at a time on top of an ink-based detection backbone; Scenario 6 enables every component simultaneously.

**Table 2.** Six ablation scenarios. Bold cells differ from Scenario 1. Each scenario isolates a single architectural focus: S1 — Baseline (Zhu et al., 2022); S2 — Valence–Arousal features; S3 — Two-stage attention; S4 — Dual-branch classifier; S5 — Residual connection and SummaryAttn; S6 — Full model (all components).

| Component | S1 | S2 | S3 | S4 | S5 | S6 |
|---|---|---|---|---|---|---|
| Alignment | Single-stage | Single-stage | **Two-stage QKV** | Single-stage | Single-stage | **Two-stage QKV** |
| Residual connection | No | No | No | No | **Yes** | **Yes** |
| Sequence reduction | Avg pool | Avg pool | Avg pool | Avg pool | **SummaryAttn** | **SummaryAttn** |
| Fusion | Feature-level | Feature-level | Feature-level | **Dual branch** | Feature-level | **Dual branch** |
| VA features (64-d) | No | **Yes** | No | No | No | **Yes** |
| Region source | Faster R-CNN | Ink-based | Ink-based | Ink-based | Ink-based | Ink-based |
| Optimizer | Adam | Adam | Adam | Adam | Adam | **AdamW** |
| Regions | m = 2 | k = 36 | k = 36 | k = 36 | k = 36 | k = 36 |
| Cross-modal gating | Sigmoid (elem-wise) | Sigmoid (elem-wise) | **L2-norm cosine** | Sigmoid (elem-wise) | Sigmoid (elem-wise) | **L2-norm cosine** |
| Output fusion | Single C (avg pool) | Single C (avg pool) | (C_img, C_txt) avg pool | Single C (avg pool) | Single C (SummaryAttn) | **(C_img, C_txt) SummaryAttn** |

All experiments are run on a laptop with an Intel Core i5-11400H CPU, 16 GB of RAM, and an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM), using Python 3.8+, PyTorch, Hugging Face Transformers, and OpenCV.

---

## 4. Results and Discussion

### 4.1 Data and Preprocessing Statistics

BERT tokenization with `max_length = 128` produces strongly right-skewed token-length distributions on KIDO (Mean = 13.7 / 14.4 tokens for *Happiness* / *Sadness*; Figure 3), so truncation affects only a negligible fraction of samples. A word-cloud analysis (Figure 4) shows that the lexical content is highly discriminative: *Happiness* is dominated by *happy*, *happiness*, *family*, *love*, and *friends*, whereas *Sadness* is dominated by *sad*, *sadness*, *upset*, *unhappy*, and *alone*. The ink-based detector yields ~7.2 active regions per drawing on average (Figure 5) with a modal value of one or two regions; 47% of drawings contain 1–5 active regions and only a tiny fraction reaches the limit $K = 36$. Zero-padded slots are excluded by an attention mask. The EmoBank statistics expose an asymmetry that later affects the VA regressor: Valence is broadly distributed (Mean = 3.06, Std ≈ 0.98) while Arousal is concentrated around the scale midpoint (Mean ≈ 3.47, Std = 0.26), which yields a much weaker training signal for Arousal.

**Figure 3.** Token-length distribution of reflective texts after BERT tokenization (per class).

![Token-length distribution](../Dataset/Results/kido_text_length.png)

**Figure 4.** Word cloud of KIDO reflective texts after stop-word removal (per class).

![Word cloud of KIDO reflective texts](../Dataset/Results/kido_wordcloud.png)

**Figure 5.** Distribution of active regions per drawing (per class) after the ink-based detector.

![Distribution of active regions](../Dataset/Results/kido_region_count.png)

Figure 6 illustrates the full nine-step ink-based region detection pipeline on representative samples from both emotion classes: (1) the original scanned drawing is loaded in BGR; (2) converted to grayscale; (3) binarized with adaptive Otsu thresholding; (4) auto-inverted so that ink becomes bright foreground; (5) refined by morphological closing to repair broken strokes; (6) cleaned by morphological opening to remove isolated noise; (7) external contours are identified and scored by Equation 3; (8) overlapping bounding boxes are merged with an IoU threshold of 0.15; and (9) the top $K = 36$ regions are retained. In the final stage, the bounding boxes successfully isolate meaningful ink elements — human figures, objects, and scene components — rather than empty background or noise artifacts. For *Happiness* drawings, which tend to depict interacting figures or group activities, the detector separates each figure or activity element into distinct regions; for *Sadness* drawings, which often portray a solitary figure or a passive scene, the detector yields fewer but equally representative regions. The consistency across classes is corroborated by the nearly identical mean region counts (7.3 vs. 7.1; Figure 5), confirming that the method does not introduce a detection bias toward either class. Drawings with very few strokes produce as few as one or two regions (the modal value), while visually complex scenes with many separated ink elements can reach the full $K = 36$ slots — a natural reflection of children's diverse drawing styles rather than a failure of the detector.

**Figure 6.** Ink-based region detection pipeline: (1) Original Image → (2) Grayscale → (3) Adaptive Binarization → (4) Auto Invert → (5) Morphological Closing → (6) Morphological Opening → (7) Region Detection → (8) Bounding Box Merging → (9) Top-K 36 Regions.

![Ink-based region detection pipeline](../Dataset/process_and_result_inkbased.png)

### 4.2 VA Regressor Performance

The VA regressor is trained on EmoBank for 10 epochs and monitored at the end of every epoch with two metrics that are well aligned with the joint loss used during training: the Mean Squared Error (MSE), which captures the absolute error of the prediction, and the Concordance Correlation Coefficient (CCC), which simultaneously measures correlation, mean shift, and variance mismatch. Both trajectories are shown in Figure 7.

**Figure 7.** Per-epoch validation metrics of the VA regressor on EmoBank for *Valence* and *Arousal*: (a) MSE; (b) CCC.

(a)

![VA regressor MSE curve](../Dataset/Checkpoints/va_regressor/va_training_mse.png)

(b)

![VA regressor CCC curve](../Dataset/Checkpoints/va_regressor/va_training_ccc.png)

Figure 7a shows that the validation MSE drops sharply between epoch 1 and epoch 2 and then keeps decreasing more gradually, reaching its lowest value at epoch 5; small fluctuations in later epochs are typical of fine-tuning with a small validation set. Figure 7b shows that CCC for *Valence* climbs quickly into a stable plateau between roughly 0.75 and 0.79, while CCC for *Arousal* stays markedly lower (around 0.46–0.56) throughout training. This systematic gap between the two dimensions is consistent with the EmoBank distribution: the broad spread of *Valence* (Std ≈ 0.98) provides a much stronger learning signal than the narrow concentration of *Arousal* (Std ≈ 0.26). Because the two metrics must be optimized jointly, the best checkpoint is selected as the epoch that simultaneously minimizes total MSE and yields the highest mean CCC over both dimensions; this corresponds to **epoch 5**, which is then used unchanged in all subsequent stages. On the EmoBank test set, the best checkpoint attains MSE = 0.0642 and CCC = 0.7691 for *Valence* and MSE = 0.0731 and CCC = 0.5196 for *Arousal* — a moderate but still informative agreement, with no test–validation gap exceeding 0.04 CCC on either dimension, indicating that the regressor does not overfit. The qualitative scatter plots in Figure 8 confirm these patterns: predictions for *Valence* concentrate tightly around the diagonal with a mild *regression-toward-the-mean* bias for very low values, whereas predictions for *Arousal* are more dispersed at the extremes where training samples are sparse.

**Figure 8.** Predicted vs. true values on the EmoBank test set: (a) *Valence*; (b) *Arousal*.

(a)

![Predicted vs true Valence](../Dataset/Checkpoints/va_regressor/va_pred_vs_true_valence.png)

(b)

![Predicted vs true Arousal](../Dataset/Checkpoints/va_regressor/va_pred_vs_true_arousal.png)

When the best checkpoint is applied to KIDO, the per-class summary in Table 3 shows that Valence cleanly separates the two classes (Mean *Happiness* = 3.95 vs. Mean *Sadness* = 2.17, Cohen's d ≈ 4.53), whereas the Arousal means differ by only 0.14 points, in line with the limited Arousal variability in EmoBank. The two-dimensional scatter in Figure 9 confirms that *Happiness* and *Sadness* form well-separated clusters along the Valence axis but largely overlap along the Arousal axis. Discretizing the continuous coordinates into the eight Russell-style labels produces a sharp, interpretable distribution that is visualized in Figure 10: in *Happiness*, *Excited* (53.2%) and *Happy* (27.0%) dominate, while in *Sadness* the largest groups are *Sad* (37.4%), *Depressed* (29.1%), and *Tense* (19.1%) — a profile that no binary scheme can capture.

**Table 3.** Statistics of the predicted (Valence, Arousal) on the KIDO test set.

| Class | N | Mean V | Std V | Mean A | Std A |
|---|---:|---:|---:|---:|---:|
| *Happiness* | 816 | 3.9472 | 0.3484 | 3.5290 | 0.2653 |
| *Sadness* | 816 | 2.1683 | 0.4325 | 3.3888 | 0.2433 |

**Figure 9.** Per-sample distribution of (Valence, Arousal) on the KIDO test set.

![VA scatter plot](../Dataset/Results/va_scatter.png)

**Figure 10.** Distribution of the eight VA-derived emotion labels per class (KIDO, Train + Test).

![VA label distribution](../Dataset/Results/va_label_dist.png)

### 4.3 ITIN Training and Final Evaluation

Training the ITIN for 29 epochs produces the loss/accuracy trajectory summarized in Figure 11. The training loss decreases by 99.67%, with three clearly distinguishable phases that follow the StepLR drops at epochs 10 and 20. Validation accuracy fluctuates within a narrow 96.03–97.33% band; the highest value (97.33%) is reached at epoch 17, which becomes the final checkpoint. The freezing of BERT contributes to the stability of training, while the StepLR schedule lets the model perform fine-grained refinement once the loss landscape has been roughly explored.

**Figure 11.** Training loss (left) and validation accuracy (right) of the ITIN over 29 epochs.

![ITIN training curves](../Dataset/Results/training_curves.png)

On the test set of 1,632 samples, the final checkpoint reaches the performance reported in Table 4. The model attains 97.06% accuracy and an F1-Macro of 0.9706, with a remarkably balanced per-class behavior (only 0.0002 difference in F1 between the two classes). Out of 1,632 samples only 48 are misclassified, split into 21 *False Negatives* and 27 *False Positives* (Figure 12), and the calibration bar chart (Figure 13) yields ECE = 0.0262, indicating that the model is only mildly over-confident, as is common for deep classifiers without explicit temperature scaling (Guo et al., 2017).

**Table 4.** Classification report on the KIDO test set (best ITIN checkpoint).

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| *Happiness* | 0.9672 | 0.9743 | 0.9707 | 816 |
| *Sadness* | 0.9741 | 0.9669 | 0.9705 | 816 |
| **Macro avg** | **0.9706** | **0.9706** | **0.9706** | **1,632** |
| **Accuracy** | | | **0.9706** | **1,632** |

**Figure 12.** Confusion matrix on the KIDO test set: absolute counts (left) and row-normalized (right).

![Confusion matrix](../Dataset/Results/confusion_matrix.png)

**Figure 13.** Calibration bar chart of the ITIN classifier by confidence bin (ECE = 0.0262).

![Calibration bars](../Dataset/Results/calibration_bars.png)

### 4.4 Ablation Study

The six ablation scenarios were trained with identical hyperparameters and evaluated on the same test set. Their headline numbers are reported in Table 5; each row corresponds to a single training configuration, and the last column lists the change in accuracy with respect to the baseline.

**Table 5.** Ablation results on the KIDO test set.

| Scenario | Accuracy | Precision | Recall | F1-Macro | ECE | ΔAcc |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 96.51% | 0.9653 | 0.9651 | 0.9651 | 0.0135 | — |
| S2 | 96.88% | 0.9688 | 0.9688 | 0.9687 | 0.0249 | +0.37 pp |
| S3 | 96.32% | 0.9633 | 0.9632 | 0.9632 | 0.0171 | −0.19 pp |
| S4 | 96.51% | 0.9653 | 0.9651 | 0.9651 | 0.0278 | 0.00 pp |
| S5 | 96.45% | 0.9648 | 0.9645 | 0.9645 | 0.0274 | −0.06 pp |
| **S6** | **97.06%** | **0.9706** | **0.9706** | **0.9706** | **0.0262** | **+0.55 pp** |

Among the four single-component additions, only the VA feature improves the baseline (+0.37 pp). The remaining single additions are flat (Dual Branch: 0.00 pp) or marginally below the baseline (Two-Stage Attention: −0.19 pp; Residual + SummaryAttn: −0.06 pp). When all components are activated together (Scenario 6), however, the accuracy jumps to 97.06%, that is, +0.55 pp above the baseline and +0.18 pp above the best single-component scenario. Although the absolute number is small, it corresponds to a 15.8% relative reduction in the error rate of an already strong baseline.

This pattern reveals a clear *synergy effect*: components that fail to improve performance individually become beneficial when combined with a continuous affective signal. Two-stage attention and dual-branch fusion both increase the expressive capacity of the network, but without an explicit affective anchor they overfit or dilute the discriminative signal of the baseline. The VA feature acts as that anchor: by injecting a low-dimensional, semantically meaningful representation into both branches, it provides the alignment and gating mechanisms with a target around which to organize cross-modal attention. The slight ECE increase from 0.0135 (Baseline) to 0.0262 (Full Model) reflects the higher capacity of the full architecture and is still small in absolute terms.

### 4.5 Qualitative Analysis and Error Gallery

A closer look at the (Valence, Arousal) distribution explains where the residual errors come from. Using each class's mean ± 1.5σ as a "core zone", the upper bound of *Sadness* sits at V ≈ 2.82, while the lower bound of *Happiness* sits at V ≈ 3.42. Samples whose predicted Valence falls in the band V ∈ [2.82, 3.42] therefore lie outside the core of either class — roughly 13.4% of the test set, or about 110 samples. The Arousal axis, in contrast, is essentially non-discriminative on KIDO (overlap mass is dominant), so the cross-modal interaction layer learns to weight Valence much more heavily than Arousal.

To make this analysis concrete, an *error gallery* of 16 misclassified samples (8 false negatives + 8 false positives) is shown in Figure 14.

**Figure 14.** Error gallery showing 16 misclassified samples (8 *False Negatives* in rows 1–8 and 8 *False Positives* in rows 9–16).

![Error gallery](../Dataset/Results/error_gallery/error_gallery_grid.png)

The *false negative* group is dominated by samples whose reflective text falls inside (or below) the ambiguous Valence band. For example, *"We were so scared we quickly got in the car"* (V = 2.09) and *"There is a boy going out in the rain"* (V = 2.90) are both labeled *Happiness* in KIDO, but the VA regressor honestly reports a strongly negative polarity, which then drags the multimodal classifier toward *Sadness*. The *false positive* group exhibits the symmetric pattern: many *Sadness* labels are attached to drawings whose reflective text is poetic, philosophical, or future-oriented — *"Surely one day everyone will be happy"* (V = 3.78), *"I love school"* (V = 3.95), and *"I made this picture beautifully"* (V = 4.04) — so the VA signal is strongly positive and the model follows it. In aggregate, there are 27 false positives versus 21 false negatives, an asymmetry that reflects a recurring cognitive pattern in the dataset: when children feel sad, they often draw and write about *comfort objects* or *future hopes*, producing positive lexical surfaces whose pragmatic intent is the opposite. This is a fundamental linguistic challenge for affective analysis on children, and not an architectural failure of the cross-modal interaction itself.

### 4.6 Discussion

The proposed pipeline removes manual judgment from the inference loop entirely: an ink-based detector produces region proposals deterministically, BERT + BiGRU encodes the reflective text, and the RoBERTa-based VA regressor transforms the same text into a continuous (Valence, Arousal) pair that is re-projected into eight Russell-style descriptive labels (Table 1). The full architecture reaches 97.06% accuracy and F1-Macro 0.9706 on the publisher-defined test set (Table 5). The ablation isolates the contribution of the VA signal: adding the 64-dimensional VA feature alone raises accuracy by 0.37 pp (Scenario 2), and by 0.55 pp in the Full Model (Scenario 6), corresponding to a 15.8% relative reduction in error rate. Scenarios 3 and 4 confirm that two-stage attention and dual-branch fusion only become productive once VA provides an affective anchor, while the model's near-exclusive reliance on Valence — largely ignoring the non-discriminative Arousal axis — demonstrates that cross-modal attention re-weights informative VA components without manual feature selection.

On KIDO, Çiftçi et al. (2025) reported best unimodal results of DenseNet121 (image only, F1 = 79.03%) and ALBERT (text only, accuracy = 97.47%). The proposed multimodal model reaches 97.06% accuracy — –0.41 pp below the strongest unimodal text result but +18.03 pp above the best unimodal image result — with the fairer gain being +0.55 pp over the multimodal ITIN baseline (Scenario 1). Compared with the original ITIN of Zhu et al. (2022) on MVSA-Single (75.19% accuracy on a three-class sentiment task), the numbers are not directly comparable but validate that the architecture transfers successfully from natural social-media imagery to abstract children's drawings; to the best of our knowledge, this is the first published architecture integrating continuous Valence–Arousal into an image–text interaction network specifically for children's drawings. The system is intended as an *assistive screening tool* for teachers, school counselors, and parents who already use drawing as part of their interaction with elementary and middle-school children, where the low ECE (0.0262) ensures that high-confidence predictions are reliable and low-confidence outputs signal the need for human review.

---

## 5. Conclusion

This study proposed and validated a multimodal architecture that integrates a continuous Valence–Arousal signal into an Image–Text Interaction Network for binary happiness–sadness classification of children's drawings paired with reflective texts. A RoBERTa-based VA regressor is trained on EmoBank, used to extract a 64-dimensional VA feature from each KIDO sample, and integrated into a modified ITIN that combines an ink-based region detector, BERT + BiGRU text encoding, two-stage QKV cross-attention with adaptive gating, residual fusion with SummaryAttn pooling, and a dual-branch logit-level classifier.

On the publisher-defined KIDO test set, the full model attains 97.06% accuracy, F1-Macro 0.9706, and ECE 0.0262 — a 15.8% relative reduction in error rate over the ITIN baseline. The ablation study confirms that the VA feature is the only single addition that improves the baseline and acts as a catalyst enabling two-stage attention, dual-branch fusion, residual connections, and SummaryAttn to deliver a joint gain of 0.55 pp. Beyond classification, the continuous (Valence, Arousal) pair is mapped into eight Russell-style labels, giving practitioners a richer affective profile than a binary verdict. The remaining 2.94% of errors concentrate in a Valence ambiguity band and in cases where children use positive lexicalizations as a coping mechanism. Future work will address three directions: replacing fixed morphological kernels with stroke-thickness estimates for adaptive region detection, domain-adapting the VA regressor with psychologist-annotated children's texts to strengthen the Arousal signal, and integrating Grad-CAM and attention visualizations to support model explainability in educational and mental-health settings.

---

## References

Anderson, P., He, X., Buehler, C., Teney, D., Johnson, M., Gould, S., & Zhang, L. (2018). Bottom-up and top-down attention for image captioning and visual question answering. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 6077–6086). `https://doi.org/10.1109/CVPR.2018.00636`

Al Saadi, N. (2025). Children's drawings: An expression of the psychological states experienced by the child. *Open Journal of Social Sciences*, *13*(10), 705–717. `https://doi.org/10.4236/jss.2025.1310040`

Bahdanau, D., Cho, K., & Bengio, Y. (2016). Neural machine translation by jointly learning to align and translate. In *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*. `https://doi.org/10.48550/arXiv.1409.0473`

Baltrušaitis, T., Ahuja, C., & Morency, L.-P. (2018). Multimodal machine learning: A survey and taxonomy. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, *41*(2), 423–443. `https://doi.org/10.1109/TPAMI.2018.2798607`

Bautista, J. L., & Shin, H. S. (2025). Speech emotion recognition model based on joint modeling of discrete and dimensional emotion representation. *Applied Sciences*, *15*(2), 623. `https://doi.org/10.3390/app15020623`

Bin Saeed, Q., & Cha, Y. (2025). Multi-modal deep-attention-BiLSTM based early detection of mental health issues using social media posts. *Scientific Reports*, *15*(1), 35152. `https://doi.org/10.1038/s41598-025-19141-0`

Boateng, G., Santhanam, P., Fleisch, E., Lüscher, J., Pauly, T., Scholz, U., Bodenmann, G., & Kowatsch, T. (2022). "Are you okay, honey?": Recognizing emotions among couples managing diabetes in daily life using multimodal real-world smartwatch data. *arXiv*. `https://doi.org/10.48550/arXiv.2208.08909`

Brechet, C., Picard, D., & Baldy, R. (2007). Expression des émotions dans le dessin d'un homme chez l'enfant de 5 à 11 ans. *Canadian Journal of Experimental Psychology*, *61*(2), 142–153. `https://doi.org/10.1037/cjep2007015`

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. In *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 2, Short Papers* (pp. 578–585). `https://aclanthology.org/E17-2092/`

Burkitt, E., Barrett, M., & Davis, A. (2007). Effects of different emotion terms on the size and colour of children's drawings. *International Journal of Art Therapy*, *14*(2), 74–84. `https://doi.org/10.1080/17454830701529567`

Chen, Y., Yuan, J., Zhao, L., Luo, R., Davis, L., & Metaxas, D. N. (2021). More than just attention: Learning cross-modal attentions with contrastive constraints. *arXiv*. `https://doi.org/10.48550/arXiv.2105.09597`

Cherney, I. D., Seiwert, C. S., Tara, M. D., & Flichtbeil, J. D. (2006). Children's drawings: A mirror to their minds. *Educational Psychology*, *26*(1), 127–142. `https://doi.org/10.1080/01443410500344167`

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734). `https://doi.org/10.3115/v1/D14-1179`

Çiftçi, S., Karci, H., Karaca, N., Söylemez, B., & Koçakoğlu, H. (2025). Emotion analysis of children's drawings. *IEEE Access*, *13*, 159730–159748. `https://doi.org/10.1109/ACCESS.2025.3606359`

Crawford, E., Gross, J., Patterson, T., & Hayne, H. (2012). Does children's colour use reflect the emotional content of their drawings? *Infant and Child Development*, *21*(2), 198–215. `https://doi.org/10.1002/icd.742`

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics* (pp. 4171–4186). `https://doi.org/10.18653/v1/N19-1423`

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16×16 words: Transformers for image recognition at scale. *arXiv*. `https://doi.org/10.48550/arXiv.2010.11929`

Driessnack, M. (2005). Children's drawings as facilitators of communication: A meta-analysis. *Journal of Pediatric Nursing*, *20*(6), 415–423. `https://doi.org/10.1016/j.pedn.2005.03.011`

Ekman, P. (1992). An argument for basic emotions. *Cognition & Emotion*, *6*(3–4), 169–200. `https://doi.org/10.1080/02699939208411068`

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning* (Vol. 70, pp. 1321–1330). `https://proceedings.mlr.press/v70/guo17a.html`

Han, D., Tohti, T., & Hamdulla, A. (2022). Attention-based transformer-BiGRU for question classification. *Information*, *13*(5), 214. `https://doi.org/10.3390/info13050214`

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). `https://doi.org/10.1109/CVPR.2016.90`

Hutson, A. D., & Yu, H. (2021). A robust permutation test for the concordance correlation coefficient. *Pharmaceutical Statistics*, *20*(4), 696–709. `https://doi.org/10.1002/pst.2101`

Khlaif, A. I., Naceur, M. S., & Kherallah, M. (2025). AI-driven classification of children's drawings for pediatric psychological evaluation: An ensemble deep learning approach. *Journal of Robotics and Control*, *6*(1), 124–139. `https://doi.org/10.18196/jrc.v6i1.23302`

Lee, L.-H., Li, J.-H., & Yu, L.-C. (2022). Chinese EmoBank: Building valence-arousal resources for dimensional sentiment analysis. *ACM Transactions on Asian and Low-Resource Language Information Processing*, *21*(4), Article 65, 1–18. `https://doi.org/10.1145/3489141`

Lee, T.-G., & Yoo, J.-H. (2025). Interpretable autism screening via object-based analysis of child-drawn sketches. *IEEE Access*, *13*, 211138–211148. `https://doi.org/10.1109/ACCESS.2025.3642950`

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv*. `https://doi.org/10.48550/arXiv.1907.11692`

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In *7th International Conference on Learning Representations (ICLR)*. `https://doi.org/10.48550/arXiv.1711.05101`

Mahadevkar, S., Patil, S., & Kotecha, K. (2024). Enhancement of handwritten text recognition using AI-based hybrid approach. *MethodsX*, *12*, 102654. `https://doi.org/10.1016/j.mex.2024.102654`

Mendes, G. A., & Martins, B. (2023). Quantifying valence and arousal in text with multilingual pre-trained transformers. In J. Kamps et al. (Eds.), *Advances in Information Retrieval (ECIR 2023)* (Lecture Notes in Computer Science, Vol. 13980). Springer. `https://doi.org/10.1007/978-3-031-28244-7_6`

Moula, Z., Walshe, N., & Lee, E. (2021). Making nature explicit in children's drawings of wellbeing and happy spaces. *Child Indicators Research*, *14*(4), 1653–1675. `https://doi.org/10.1007/s12187-021-09811-6`

Pinto, J., Fred, A., & Silva, H. P. (2019). Biosignal-based multimodal emotion recognition in a valence-arousal affective framework applied to immersive video visualization. In *2019 41st Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC)* (pp. 3577–3583). `https://doi.org/10.1109/EMBC.2019.8856950`

Quaglia, R., Longobardi, C., Iotti, N. O., & Prino, L. E. (2015). A new theory on children's drawings: Analyzing the role of emotion and movement in graphical development. *Infant Behavior and Development*, *39*, 81–91. `https://doi.org/10.1016/j.infbeh.2015.02.009`

Restoy, S., Martinet, L., Sueur, C., & Pelé, M. (2022). Draw yourself: How culture influences drawings by children between the ages of two and fifteen. *Frontiers in Psychology*, *13*, Article 940617. `https://doi.org/10.3389/fpsyg.2022.940617`

Scherer, K. R. (2005). What are emotions? And how can they be measured? *Social Science Information*, *44*(4), 695–729. `https://doi.org/10.1177/0539018405058216`

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2023). Attention is all you need. *arXiv*. `https://doi.org/10.48550/arXiv.1706.03762`

Yang, X., Feng, S., Wang, D., & Zhang, Y. (2021). Image-text multimodal emotion classification via multi-view attentional network. *IEEE Transactions on Multimedia*, *23*, 4014–4026. `https://doi.org/10.1109/TMM.2020.3035277`

Ye, L. (2025). Sentiment analysis using multi-modal fusion: A weighted integration of BERT, ResNet, and CNN. *Informatica*, *49*(24). `https://doi.org/10.31449/inf.v49i24.8315`

Yu, Q., Zhao, H., & Wang, Z. (2019). Attention-based bidirectional gated recurrent unit neural networks for sentiment analysis. In *Proceedings of the 2nd International Conference on Artificial Intelligence and Pattern Recognition* (pp. 116–119). `https://doi.org/10.1145/3357254.3357262`

Zhang, Z., Wang, W., Zhu, L., & Tang, Z. (2025). TAG-fusion: Two-stage attention guided multi-modal fusion network for semantic segmentation. *Digital Signal Processing*, *156*(Part A), 104807. `https://doi.org/10.1016/j.dsp.2024.104807`

Zhao, J., Wang, Y., Bao, J., Wu, Y., & He, X. (2022). Fine- and coarse-granularity hybrid self-attention for efficient BERT. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)* (pp. 4811–4820). `https://doi.org/10.18653/v1/2022.acl-long.330`

Zheng, F., Li, W., Wang, X., Wang, L., Zhang, X., & Zhang, H. (2022). A cross-attention mechanism based on regional-level semantic features of images for cross-modal text–image retrieval in remote sensing. *Applied Sciences*, *12*(23), 12221. `https://doi.org/10.3390/app122312221`

Zhu, T., Li, L., Yang, J., Zhao, S., Liu, H., & Qian, J. (2022). Multimodal sentiment analysis with image–text interaction network. *IEEE Transactions on Multimedia*, *25*, 3375–3387. `https://doi.org/10.1109/TMM.2022.3160060`
