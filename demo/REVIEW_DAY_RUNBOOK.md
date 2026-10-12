# Live Demo & Review Day Runbook

**Project:** UE24CS352A Machine Learning Mini-Project  
**Topic:** Fine-Grained Caption-Image Retrieval (G vs L1 vs L2)  
**Target Environment:** Windows / PowerShell / CPU Only  

---

## 1. Quick Start & Execution Commands

### Working Directory
Ensure you are in the project root:
```powershell
cd C:\Users\abhyu\Documents\ML\Mini-project
```

### Launch Web Interface (Primary Demo)
```powershell
python app.py
```
- Starts local server at: **`http://127.0.0.1:7860`**
- Starts in ~5–10 seconds on laptop CPU.
- Uses compact precomputed gallery embeddings in `demo_assets/` (no GPU, no feature extraction at runtime).

---

## 2. Tested & Verified Demo Queries

The following queries have been verified on CPU and demonstrate the differences in ranking between Global (G) and Weighted Local (L2) matching:

1. **`"a man riding a bicycle"`**
   - **G (Baseline):** #1 ID 316 (score 0.15) — captures general outdoor/street context
   - **L2 (Ours):** #1 ID 800 (score 0.61) (`4923272678.jpg` - "a man in a black hat and jacket is riding his bicycle")
   - **Key takeaway:** L2 aligns the words "man" and "bicycle" directly to the respective spatial regions.

2. **`"two people standing next to a car"`**
   - **G (Baseline):** #1 ID 589 (score 0.37)
   - **L2 (Ours):** #1 ID 587 (score 0.62) (`4161829222.jpg` - police officer approaching vehicle)
   - **Key takeaway:** Spatial multi-object alignment ("people", "next to", "car").

3. **`"a dog running through the grass"`**
   - **G (Baseline):** #1 ID 956 (score 0.26)
   - **L2 (Ours):** #1 ID 78 (score 0.56) (`16626851.jpg` / `2751602672.jpg` / `3514194772.jpg`)
   - **Key takeaway:** Action and scene grounding ("dog", "running", "grass").

4. **`"a woman holding a baby near a window"`**
   - **G (Baseline):** #1 ID 344 (score 0.31)
   - **L2 (Ours):** #1 ID 126 (score 0.50) (`2165724565.jpg` - "a woman with short black hair in a blue t shirt holds a baby")
   - **Key takeaway:** Isolates specific multi-entity interactions ("woman", "holding", "baby").

> **Note on Score Magnitudes:** Raw scores from G (~0.15–0.35) and L2 (~0.50–0.65) cannot be compared as measures of model "confidence." G computes the cosine between two averaged vectors; L2 sums maximum word-region similarities. Each score is calibrated only within its own model; evaluate relative ranking (Recall@K and mean rank), not cross-model score magnitudes.

---

## 3. Reviewer Walkthrough Order

1. **Step 1: Set the Context (30 seconds)**
   - Explain the baseline: Global model (G) compresses all 49 image regions and all caption tokens into single average vectors.
   - Introduce our hypothesis: Global averaging dilutes fine-grained entities; Late Interaction (L2) matches each word to its best spatial region and learns token importance weights.

2. **Step 2: Submit a Query (e.g., `"a man riding a bicycle"`)**
   - Point out the side-by-side Top-5 galleries:
     - **Left Column:** Baseline (G) results.
     - **Right Column:** Our Model (L2) results.
   - Compare retrieved items: L2 retrieves the direct ground-truth match at Rank 1.

3. **Step 3: Explain the Heatmap Visualization**
   - Located below the galleries.
   - Shows the 7×7 similarity map bilinearly interpolated over the Top-1 retrieved result.
   - Highlights the top words by learned weight $w_t$.
   - **Observation:** Informative content words ("man", "bicycle") receive high weights and localize on the object regions, whereas filler words receive near-zero weights.
   - **Diagnostic Status:** If raw image files are missing, the visualization honestly indicates that the 7×7 feature map is displayed over an informative placeholder card.

---

## 4. CLI Fallback Procedure (Terminal-Only)

If the web browser or Gradio UI experiences network/port conflicts during the review, use the terminal CLI directly:

```powershell
# Query 1:
python app.py --cli "a man riding a bicycle"

# Query 2:
python app.py --cli "two people standing next to a car"

# Query 3:
python app.py --cli "a dog running through the grass"

# Query 4:
python app.py --cli "a woman holding a baby near a window"
```

The CLI prints the top-5 retrieved gallery indices and matching scores for both baseline (`g_global`) and ours (`l2_weighted`).

---

## 5. Troubleshooting & Asset Notes

| Issue | Cause | Fix |
|---|---|---|
| **Port 7860 already in use** | A previous Gradio instance is occupying port 7860 | Run in PowerShell: `Get-NetTCPConnection -LocalPort 7860 -ErrorAction SilentlyContinue \| ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }`, then restart `python app.py`. |
| **Missing Gradio module** | Environment python missing gradio | Run `pip install gradio`. |
| **Placeholder cards in gallery** | Raw Flickr30k `.jpg` image files were not transferred to laptop (only cached features were transferred) | Expected behavior: The app displays diagnostic placeholder cards showing the gallery index, filename, and reference caption snippet so retrieval evaluation remains testable. |
| **Out-of-memory error** | Large batch processing | The demo runs on CPU with pre-extracted float16 embeddings; requires < 500 MB RAM. |

---

## 6. Video Recording Checklist (OBS / Screen Capture)

- [ ] Resolution set to 1080p (1920×1080), 30 fps.
- [ ] Browser window zoomed to 110% for crisp readability of scores and captions.
- [ ] Terminal window open on one half, browser on the other (optional for showing CLI).
- [ ] Query 1 demonstrated: `"a man riding a bicycle"`.
- [ ] Query 2 demonstrated: `"a woman holding a baby near a window"`.
- [ ] Scroll down to highlight the L2 alignment heatmap for the Top-1 result.
- [ ] Record a 60–90 second clip showing query input, instant search response, and heatmap rendering.
