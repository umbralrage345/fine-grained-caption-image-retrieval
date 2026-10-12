# Contributions & Division of Work

Course: UE24CS352A Machine Learning, mini-project (Team of 2).

## Team Members
- **Person A:** Abhyudaya Hegde (Repository Owner, Pipeline & Data Lead)
- **Person B:** Collaborator (Model Encoders, Scorer Formulations & Demo Lead)

---

## Planned vs. Executed Work Breakdown

The division of work established in the project design:

| Component / Task | Lead Contributor | Implementation & Verification Status |
|---|---|---|
| **Repository Setup & Interface Contracts** | Person A | Completed (`docs/interfaces.md`, directory structure, gitignore) |
| **Data Acquisition & Preprocessing** | Person A | Completed on Kaggle (`dataset_flickr30k.json`, vocabulary, tokenization, GloVe matrix) |
| **ResNet-50 Region Feature Extraction** | Person A | Completed on Kaggle (`train/val/test_regions.npy`, 49×2048 float16) |
| **Model Encoders & Scoring Rules (G, L1, L2)** | Person B | Completed (`src/models.py`, `src/losses.py`, test suite) |
| **Training Pipeline & Checkpoint Selection** | Person B | Completed (`src/train.py`, InfoNCE, AdamW, cosine schedule) |
| **Full Flickr30k Training Execution (G & L2)** | Person A / Shared GPU | Completed on Kaggle GPU (25 epochs, seed 42) |
| **Retrieval Evaluator (T2I & I2T)** | Person A | Completed (`src/evaluate.py`, chunked scoring, rank math, sanity checks) |
| **Query-Difficulty Bucket Analysis** | Person A | Completed (`src/buckets.py`, 5 heuristic categories) |
| **Heatmap Visualization & Live Gradio Demo** | Person B | Completed (`src/viz.py`, `app.py`, CPU packaging) |
| **Slide Deck & Presentation Documentation** | Person B | Initial draft created; updated jointly for final review |

---

## Joint & Collaborative Contributions
- **Joint Analysis:** Interpreting the divergence between Text-to-Image gains (+2.14 percentage points on R@10) and Image-to-Text performance (G > L2), identifying that asymmetric MaxSim acts as an intentional text-querying mechanism.
- **Evaluation Sanity Checking:** Verification of rank computation using synthetic random and identity score matrices.

---

## AI Assistant Disclosure
- An AI coding assistant (Google Antigravity / Gemini) was utilized pair-programming style for:
  - Drafting initial boilerplate code and repository structure.
  - Scripting PowerPoint generation (`python-pptx`) to ensure clean table formatting.
  - Automating provenance audits, metric sanity tests, and verification scripts.
- All experimental formulations, loss definitions, scoring architectures, and verified numbers were human-reviewed, audited, and checked against the project requirements.
