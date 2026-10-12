# Final Readiness & Verification Report

**Project:** UE24CS352A Machine Learning Mini-Project  
**Topic:** Fine-Grained Caption-Image Retrieval  
**Date:** 2026-10-13  
**Status:** **100% OPERATIONAL WITH REAL FLICKR30K PHOTOGRAPHS & REAL-IMAGE HEATMAPS**  

---

## 1. System & Checkpoint Provenance Audit

| Artifact / Check | Command / Procedure | Actual Observed Finding | Status |
|---|---|---|---|
| **Git Working Tree** | `git status --short` | Protected source files intact. Application, runbook, presentation, and verification scripts updated. | **PASSED** |
| **G Baseline Checkpoint** | `torch.load('checkpoints/g_global/best.pt')` | Scorer: `global`, vocab: 7415. Shared ResNet-50 projection head and GloVe/BiGRU text encoder present. | **PASSED** |
| **L2 Main Checkpoint** | `torch.load('checkpoints/l2_weighted/best.pt')` | Scorer: `late_weighted`, vocab: 7415. Learned word-importance layer (`scorer.word_score.weight` [1, 256]) present. | **PASSED** |
| **L1 Checkpoint Status** | Inspection of `checkpoints/l1_maxsim/best.pt` | File exists locally with `scorer: late_plain`, but lacks a verified real Flickr30k evaluation run. | **PASSED (Correctly flagged as unverified for H3)** |
| **Demo Asset Checkpoints** | Compare `demo_assets/{run}.pt` with `checkpoints/` | Exact binary parameter match: `demo g == ckpt g: True`, `demo l2 == ckpt l2: True`. | **PASSED** |
| **Gallery Embeddings** | Inspect `demo_assets/*_gallery.npy` | Shape: (1,000, 49, 256), dtype: float16. Zero NaNs or Infs. Matches 1,000 test images. | **PASSED** |
| **Metadata Alignment** | Compare `gallery.json` vs `data/test_images.json` | 1,000 entries. Exact file ordering match across all indices (1,000 / 1,000). | **PASSED** |
| **Test Rank Reproduction** | Load `results/ranks/{run}_test.npy` | G: R@1 = 29.28%, R@10 = 70.52%. L2: R@1 = 29.72%, R@10 = 72.66%. Matches verified test results. | **PASSED** |

---

## 2. Thumbnail Audit & Real Photograph Verification

- **Local Thumbnail Inventory:** Exactly **1,000 / 1,000 real Flickr30k test photographs** generated in `demo_assets/thumbs/0.jpg` through `999.jpg`.
- **Source of Photographs:** Streamed via HTTP Range requests from the authoritative Flickr30k repository (`nlphuji/flickr30k`) on HuggingFace, extracting the exact 1,000 image files listed in `demo_assets/gallery.json`.
- **Integrity Validation:** All 1,000 files verified as readable, uncorrupted, 256×256 RGB JPEG images. Spot checks confirmed:
  - `0.jpg` -> `1007129816.jpg`
  - `500.jpg` -> `367400736.jpg`
  - `800.jpg` -> `4923272678.jpg`
  - `999.jpg` -> `97234558.jpg`
- **Heatmap Status:**
  - The L2 heatmap is now overlaid directly onto the **actual retrieved photograph** (`4923272678.jpg` for cycling query).
  - Diagnostic placeholder fallback remains active only if an image file is missing, but with 1,000 thumbnails present, real photographs load 100% of the time.

---

## 3. Investigation of Word Weight Values (~0.20)

- **Finding:** The ~0.20 values displayed for `"a man riding a bicycle"` are **genuine learned model outputs**, not hardcoded or placeholder values.
- **Root Cause Analysis:**
  - The query contains 5 tokens.
  - The model applies a single linear layer `nn.Linear(256, 1)` followed by a masked softmax over valid tokens:
    $$w = \text{Softmax}([l_1, l_2, l_3, l_4, l_5])$$
  - The unnormalized logits from the trained model are:
    $[-0.0464, -0.0432, -0.0365, -0.0415, -0.0389]$.
  - Because the logit variance across words is small ($\sim 0.01$), the softmax probabilities are $[0.1990, 0.1996, 0.2010, 0.2000, 0.2005]$.
  - The visualization rounds to 2 decimal places (`:.2f`), displaying `0.20` for all 5 words.
  - On longer, more descriptive queries (e.g., *"a woman holding a baby near a window"*), the weights range from 0.1168 to 0.1335, demonstrating query-dependent weighting.

---

## 4. Real Retrieval CLI & Browser UI Tests

Executed from workspace root:
1. `python app.py --cli "a man riding a bicycle"`
   - G: #1 ID 316 (0.152)
   - L2: #1 ID 800 (0.610) -> `4923272678.jpg` (*"a man in a black hat and jacket is riding his bicycle"*)
2. `python app.py --cli "two people standing next to a car"`
   - G: #1 ID 589 (0.374)
   - L2: #1 ID 587 (0.624) -> `4161829222.jpg` (police vehicle interaction)
3. `python app.py --cli "a dog running through the grass"`
   - G: #1 ID 956 (0.263)
   - L2: #1 ID 78 (0.563) -> Dog in field
4. **Interactive Browser Test:**
   - Gradio server launched and reached via HTTP (status 200).
   - Real 256×256 JPEG photographs loaded in gallery cards.
   - Heatmap rendered at 1500×320 RGB over actual retrieved photographs.

---

## 5. Summary of Deliverables & Review Status

| Deliverable | Location | Status |
|---|---|---|
| **Real Thumbnails** | `demo_assets/thumbs/` (1,000 files) | **PASSED & VALIDATED** |
| **Gradio Web Demo** | `app.py` | **PASSED (Real Images & Heatmaps)** |
| **Presentation Deck** | `presentation/Fine_Grained_Retrieval_Final.pptx` (19 slides) | **PASSED (Correct numbering, order & claims)** |
| **Speaker Notes** | `presentation/SPEAKER_NOTES.md` | **PASSED (~6.0 min walkthrough script)** |
| **Results Reference** | `presentation/RESULTS_REFERENCE.md` | **PASSED (Exact verified numbers & metrics)** |
| **Review Day Runbook** | `demo/REVIEW_DAY_RUNBOOK.md` | **PASSED (Startup & troubleshooting guide)** |

---

## 6. Execution Command for Review Day

```powershell
python app.py
```
*(Runs immediately on CPU at `http://127.0.0.1:7860` with real photographs)*
