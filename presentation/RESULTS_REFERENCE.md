# Verified Experimental Results & Reference Sheet

**Project:** Fine-Grained Caption-Image Retrieval (Flickr30k)  
**Evaluation Protocol:** 1,000 Test Images, 5,000 Caption Queries (5 captions/image)  
**Backbones:** Frozen ResNet-50 (49 regions × 2048-d) + GloVe 300-d / BiGRU  
**Embedding Dimension:** 256  
**Training:** InfoNCE Loss ($\tau = 0.05$), AdamW, 25 Epochs, Seed 42  

---

## 1. Primary Retrieval Benchmark

### Text-to-Image (T2I) Retrieval (Primary Task)
| Metric | G (Global Baseline) | L2 (Learned Weighted Local) | Absolute Difference ($\Delta$) | Metric Meaning |
|---|---:|---:|---:|---|
| **Recall@1** | 29.28% | **29.72%** | +0.44 pp | Percentage points |
| **Recall@5** | 58.68% | **59.82%** | +1.14 pp | Percentage points |
| **Recall@10** | 70.52% | **72.66%** | **+2.14 pp** | Percentage points |
| **Mean Rank** | 22.14 | **20.16** | -1.98 ranks | Average rank across 5,000 queries (lower is better) |
| **Median Rank** | 4.0 | **3.0** | -1.0 rank | Median rank across 5,000 queries (lower is better) |

*Interpretation:* L2 achieves modest, consistent improvements across all Recall thresholds on the primary text-to-image task and improves mean rank by ~2 positions.

---

### Image-to-Text (I2T) Retrieval
| Metric | G (Global Baseline) | L2 (Learned Weighted Local) | Absolute Difference ($\Delta$) | Metric Meaning |
|---|---:|---:|---:|---|
| **Recall@1** | **38.90%** | 27.70% | -11.20 pp | Percentage points |
| **Recall@5** | **69.60%** | 63.00% | -6.60 pp | Percentage points |
| **Recall@10** | **81.00%** | 75.90% | -5.10 pp | Percentage points |

---

### Overall Summed Recall
$$\text{Summed Recall} = \sum_{k \in \{1, 5, 10\}} (\text{T2I } R@k + \text{I2T } R@k)$$

- **G (Global Baseline):** **347.98**
- **L2 (Learned Weighted Local):** **328.80** ($\Delta = -19.18\text{ points}$)

*Nuanced Synthesis:* L2 is not universally superior to G. L2 is an asymmetric mechanism specialized for fine-grained text querying. In contrast, G provides stronger holistic scene summarization for image-to-text querying.

---

## 2. Query-Difficulty Analysis: Text-to-Image Recall@10

Captions segmented using heuristic keyword rule matching across 5,000 test captions:

| Query Category | Description / Heuristic | Count ($N$) | G R@10 | L2 R@10 | Delta ($\Delta$) |
|---|---|---:|---:|---:|---:|
| **Short** | $\le 8$ words | 1,148 | 65.4% | 65.4% | **0.0 pp** |
| **Long** | $\ge 12$ words | 2,447 | 72.6% | **76.3%** | **+3.7 pp** |
| **Multi-Object** | Contains *and*, *with*, *while*, *next to*, *holding* | 2,329 | 70.7% | **74.8%** | **+4.1 pp** |
| **Spatial** | Contains *next to*, *behind*, *under*, *in front of*, etc. | 619 | 68.5% | **73.2%** | **+4.7 pp** |
| **Counting** | Contains number words (*two*, *group*, *pair*, etc.) | 1,364 | 68.5% | **71.8%** | **+3.3 pp** |
| **All Captions** | Full test split | 5,000 | 70.5% | **72.7%** | **+2.2 pp** |

---

## 3. Rigorous Evaluation of Scientific Hypotheses

1. **Hypothesis H1 (Local vs Global Matching):**
   - **Partially Supported.** Supported for text-to-image retrieval (+2.14 pp on R@10); refuted on image-to-text retrieval where G outperforms L2.
2. **Hypothesis H2 (Gains concentrated on compositional queries):**
   - **Results are consistent with H2 in this evaluation.** The performance gain over G increases from short queries (0.0 pp) to counting (+3.3 pp), long (+3.7 pp), multi-object (+4.1 pp), and spatial (+4.7 pp).
   - *Methodological Caveat:* The query buckets are based on heuristic keyword matching and overlap heavily; results represent a single training run (seed 42) without confidence intervals. Statistical certainty cannot be claimed.
3. **Hypothesis H3 (Learned weights in L2 vs Equal weights in L1):**
   - **NOT TESTED / INCONCLUSIVE.** The project handoff records L1 as not trained on real Flickr30k data. Qualitative heatmaps showing noun weighting do not constitute empirical evidence that L2 outperforms an equal-weight baseline (L1).
4. **Image-to-Text Asymmetry Explanation:**
   - **Untested Hypothesis:** The hypothesis that global pooling aggregates whole-scene descriptions better across 5 captions is a plausible conjecture, but was not experimentally isolated.

---

## 4. Methodological Scope & Limitations Summary
- **Single Random Seed:** One run (seed 42); lacks confidence intervals.
- **Frozen Feature Grid:** Coarse 7×7 ResNet-50 feature maps (32×32 px per grid cell) without end-to-end vision fine-tuning.
- **Score Scale Invariance:** L2 raw scores (~0.5–0.6) and G raw scores (~0.1–0.3) reflect fundamentally different mathematical operations (MaxSim sum vs mean cosine) and must not be compared as measures of model "confidence".
