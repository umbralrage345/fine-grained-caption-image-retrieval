"""
Complete, definitive PowerPoint generator for Fine_Grained_Retrieval_Final.pptx.
Implements:
1. Exact slide reordering: Query-Difficulty (Bucket) slide placed at #14, before Heatmap (#15), Live Demo (#16), Limitations (#17), Contributions (#18), Takeaways (#19).
2. Clean, non-overlapping titles on all slides.
3. Consistent footer numbering (1/19 to 19/19) across all slides.
4. Exact verified numbers with percentage points ('pp').
5. H1 supported on T2I, H2 exploratory support, H3 explicitly marked NOT TESTED.
6. Balanced contributions slide detailing Person A, Person B, and AI disclosure.
7. Limitations slide freed of stale bullets and small demo text.
8. Live demo slide with verified tested queries and clear note on raw score scales.
"""
import sys
from pathlib import Path
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parents[1]
SRC_PPTX = ROOT / "presentation" / "Fine_Grained_Retrieval_PersonB.pptx"
OUT_PPTX = ROOT / "presentation" / "Fine_Grained_Retrieval_Final.pptx"

prs = pptx.Presentation(SRC_PPTX)
print(f"Loaded {SRC_PPTX}, original slides: {len(prs.slides)}")

# Palette
DARK_NAVY   = RGBColor(16, 37, 66)
TEAL_BLUE   = RGBColor(30, 90, 140)
LIGHT_BG    = RGBColor(245, 248, 252)
ACCENT_BLUE = RGBColor(41, 128, 185)
TEXT_DARK   = RGBColor(30, 30, 30)
WHITE       = RGBColor(255, 255, 255)
GRAY_TEXT   = RGBColor(90, 90, 90)
RED_WARN    = RGBColor(160, 40, 40)

# Helper to remove shape cleanly
def remove_shape(shape):
    sp = shape._element
    sp.getparent().remove(sp)

# ---------------------------------------------------------------------------
# Slide 11: Hypotheses — Clarify H3 is NOT TESTED
# ---------------------------------------------------------------------------
slide12 = prs.slides[11]
for shape in list(slide12.shapes):
    if shape.has_text_frame:
        txt = shape.text_frame.text
        if "11. Hypotheses" in txt:
            # Rebuild clean body
            tf = shape.text_frame
            while len(tf.paragraphs) > 1:
                p_elem = tf.paragraphs[-1]._p
                p_elem.getparent().remove(p_elem)
            bullets = [
                ("• H1 (Local vs Global): Local matching (L2) should improve Recall@K over G on text-to-image queries.", Pt(12), TEXT_DARK),
                ("• H2 (Compositionality): Retrieval gains should be larger for long, multi-object, and spatial queries.", Pt(12), TEXT_DARK),
                ("• H3 (Learned vs Equal Weights): Learned word weights (L2) should outperform uniform weights (L1).", Pt(12), TEXT_DARK),
                ("• Evaluation Status: H1 and H2 are empirically evaluated. H3 is NOT TESTED because L1 has no verified real-data run.", Pt(12), RED_WARN),
                ("• Methodological Note: Results reflect a single random seed (seed 42) without confidence intervals.", Pt(11), GRAY_TEXT),
            ]
            for text, sz, col in bullets:
                p = tf.add_paragraph()
                p.text = text
                p.font.size = sz
                p.font.color.rgb = col

# ---------------------------------------------------------------------------
# Slide 13: Results — Clean Single Header & Real Verified Numbers
# ---------------------------------------------------------------------------
slide13 = prs.slides[12]
# Remove all shapes to avoid overlapping titles
for shape in list(slide13.shapes):
    remove_shape(shape)

# Single Title
txBox = slide13.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11), Inches(0.8))
tf = txBox.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = "12. Experimental Results (Flickr30k Test Split)"
p.font.size = Pt(22)
p.font.bold = True
p.font.color.rgb = DARK_NAVY

# 1. Text-to-Image Table
lbl1 = slide13.shapes.add_textbox(Inches(0.8), Inches(1.15), Inches(5.8), Inches(0.3))
lbl1.text_frame.text = "Text-to-Image Retrieval (5,000 Captions -> 1,000 Images)"
lbl1.text_frame.paragraphs[0].font.bold = True
lbl1.text_frame.paragraphs[0].font.size = Pt(12)
lbl1.text_frame.paragraphs[0].font.color.rgb = TEAL_BLUE

table1_shape = slide13.shapes.add_table(5, 6, Inches(0.8), Inches(1.45), Inches(5.8), Inches(2.0))
t1 = table1_shape.table
t1.columns[0].width = Inches(1.8)
t1.columns[1].width = Inches(0.8)
t1.columns[2].width = Inches(0.8)
t1.columns[3].width = Inches(0.8)
t1.columns[4].width = Inches(0.8)
t1.columns[5].width = Inches(0.8)

headers1 = ["Model", "R@1", "R@5", "R@10", "Mean", "Med"]
for col_idx, h in enumerate(headers1):
    cell = t1.cell(0, col_idx)
    cell.text = h
    cell.fill.solid()
    cell.fill.fore_color.rgb = DARK_NAVY
    cell.text_frame.paragraphs[0].font.color.rgb = WHITE
    cell.text_frame.paragraphs[0].font.bold = True
    cell.text_frame.paragraphs[0].font.size = Pt(11)
    cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

data1 = [
    ["G (Global Baseline)", "29.28", "58.68", "70.52", "22.14", "4"],
    ["L2 (Weighted Local)", "29.72", "59.82", "72.66", "20.16", "3"],
    ["Delta (L2 - G)", "+0.44 pp", "+1.14 pp", "+2.14 pp", "-1.98", "-1"],
    ["Hypothesis Outcome", "Modest gain", "Consistent", "H1 Supported", "Better rank", "Lower med"]
]
for row_idx, row in enumerate(data1):
    for col_idx, val in enumerate(row):
        cell = t1.cell(row_idx + 1, col_idx)
        cell.text = val
        cell.text_frame.paragraphs[0].font.size = Pt(10)
        cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        if row_idx == 1:
            cell.text_frame.paragraphs[0].font.bold = True
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(235, 245, 255)

# 2. Image-to-Text Table
lbl2 = slide13.shapes.add_textbox(Inches(7.0), Inches(1.15), Inches(5.5), Inches(0.3))
lbl2.text_frame.text = "Image-to-Text Retrieval & Summed Recall"
lbl2.text_frame.paragraphs[0].font.bold = True
lbl2.text_frame.paragraphs[0].font.size = Pt(12)
lbl2.text_frame.paragraphs[0].font.color.rgb = TEAL_BLUE

table2_shape = slide13.shapes.add_table(4, 5, Inches(7.0), Inches(1.45), Inches(5.5), Inches(1.6))
t2 = table2_shape.table
t2.columns[0].width = Inches(1.8)
t2.columns[1].width = Inches(0.9)
t2.columns[2].width = Inches(0.9)
t2.columns[3].width = Inches(0.9)
t2.columns[4].width = Inches(1.0)

headers2 = ["Model", "R@1", "R@5", "R@10", "Summed R"]
for col_idx, h in enumerate(headers2):
    cell = t2.cell(0, col_idx)
    cell.text = h
    cell.fill.solid()
    cell.fill.fore_color.rgb = DARK_NAVY
    cell.text_frame.paragraphs[0].font.color.rgb = WHITE
    cell.text_frame.paragraphs[0].font.bold = True
    cell.text_frame.paragraphs[0].font.size = Pt(11)
    cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

data2 = [
    ["G (Global Baseline)", "38.9", "69.6", "81.0", "347.98"],
    ["L2 (Weighted Local)", "27.7", "63.0", "75.9", "328.80"],
    ["Delta (L2 - G)", "-11.20 pp", "-6.60 pp", "-5.10 pp", "-19.18"],
]
for row_idx, row in enumerate(data2):
    for col_idx, val in enumerate(row):
        cell = t2.cell(row_idx + 1, col_idx)
        cell.text = val
        cell.text_frame.paragraphs[0].font.size = Pt(10)
        cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        if row_idx == 0:
            cell.text_frame.paragraphs[0].font.bold = True
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(245, 250, 245)

# Analytical Takeaway Box
box_notes = slide13.shapes.add_textbox(Inches(0.8), Inches(3.7), Inches(11.7), Inches(3.0))
tfn = box_notes.text_frame
tfn.word_wrap = True
notes = [
    ("Key Observations & Nuanced Findings:", True, DARK_NAVY, 12),
    ("• Text-to-Image (Primary Task): L2 achieves modest, consistent improvements across all recall levels (+0.44 pp R@1, +1.14 pp R@5, +2.14 pp R@10) and cuts mean rank from 22.14 to 20.16.", False, TEXT_DARK, 11),
    ("• Image-to-Text Trade-off: G substantially outperforms L2 on I2T (-11.20 pp R@1). When querying images against 5 candidate captions, global sentence pooling naturally aggregates holistic scene descriptions.", False, TEXT_DARK, 11),
    ("• Summed Recall: G (347.98) > L2 (328.80). L2 is specialized for text querying, not general bidirectional symmetric retrieval.", False, TEXT_DARK, 11),
    ("• Untested Explanation: Why L2 underperforms on I2T remains an untested hypothesis; MaxSim was designed with text as the active query probe.", False, TEAL_BLUE, 10),
    ("• Methodological Limits: Single random seed (seed 42), 25 epochs InfoNCE (tau=0.05), no confidence intervals. L1 unverified on real data (H3 not tested).", False, GRAY_TEXT, 10),
]
for i, (txt, bold, col, sz) in enumerate(notes):
    p = tfn.paragraphs[0] if i == 0 else tfn.add_paragraph()
    p.text = txt
    p.font.bold = bold
    p.font.color.rgb = col
    p.font.size = Pt(sz)

# ---------------------------------------------------------------------------
# Slide 14: Heatmap & Interpretability — Diagnostic Framing
# ---------------------------------------------------------------------------
slide14 = prs.slides[13]
for shape in list(slide14.shapes):
    if shape.has_text_frame and "13. Heatmap" in shape.text_frame.text:
        tf = shape.text_frame
        while len(tf.paragraphs) > 1:
            p_elem = tf.paragraphs[-1]._p
            p_elem.getparent().remove(p_elem)
        h_bullets = [
            ("• Mechanism: For an L2 query-image pair, compute word-by-region cosine similarities (T words × 49 regions).", Pt(12), TEXT_DARK),
            ("• Region Maxima: For each word, determine its best-matching spatial cell in the 7×7 feature map.", Pt(12), TEXT_DARK),
            ("• Attention Weighting: Select words with highest learned weights w_t and bilinearly interpolate 7×7 maps.", Pt(12), TEXT_DARK),
            ("• Coarse Localization: Heatmaps reflect a coarse 7×7 spatial feature grid from frozen ResNet-50 layer 4 (32×32 px per grid cell).", Pt(12), TEXT_DARK),
            ("• Diagnostic Boundary: Visualizations provide qualitative alignment, not pixel-accurate segmentation.", Pt(12), RED_WARN),
            ("• Asset Notice: When local raw .jpg images are omitted, heatmap renders over diagnostic placeholder cards.", Pt(11), GRAY_TEXT),
        ]
        for text, sz, col in h_bullets:
            p = tf.add_paragraph()
            p.text = text
            p.font.size = sz
            p.font.color.rgb = col

# ---------------------------------------------------------------------------
# Slide 15: Live Demo — Move Highlights Here, Remove Stale Text
# ---------------------------------------------------------------------------
slide15 = prs.slides[14]
for shape in list(slide15.shapes):
    if shape.has_text_frame and "14. Live Demo" in shape.text_frame.text:
        tf = shape.text_frame
        while len(tf.paragraphs) > 1:
            p_elem = tf.paragraphs[-1]._p
            p_elem.getparent().remove(p_elem)
        d_bullets = [
            ("• Interactive Gradio Interface: Runs locally on CPU via precomputed float16 test gallery embeddings.", Pt(12), TEXT_DARK),
            ("• Side-by-Side Comparison: Evaluates baseline (G) and proposed (L2) Top-5 rankings for any natural query.", Pt(12), TEXT_DARK),
            ("• Note on Raw Scores: L2 raw scores (~0.5-0.6) and G raw scores (~0.1-0.3) reflect different scoring functions, not confidence.", Pt(12), TEAL_BLUE),
            ("• Tested Example Queries (CPU ~8s):", Pt(12), DARK_NAVY),
            ("    1. 'a man riding a bicycle' -> L2 #1 Top-1 retrieves ground truth cycling image (4923272678.jpg).", Pt(11), TEXT_DARK),
            ("    2. 'two people standing next to a car' -> L2 #1 correctly aligns spatial vehicle interaction (4161829222.jpg).", Pt(11), TEXT_DARK),
            ("    3. 'a woman holding a baby near a window' -> L2 #1 isolates woman and infant (2165724565.jpg).", Pt(11), TEXT_DARK),
            ("• Standalone CLI Fallback: 'python app.py --cli <query>' available for immediate terminal testing.", Pt(11), GRAY_TEXT),
        ]
        for text, sz, col in d_bullets:
            p = tf.add_paragraph()
            p.text = text
            p.font.size = sz
            p.font.color.rgb = col

# ---------------------------------------------------------------------------
# Slide 16: Limitations & Future Work — Clean, Academic, Stale Text Removed
# ---------------------------------------------------------------------------
slide16 = prs.slides[15]
for shape in list(slide16.shapes):
    remove_shape(shape)

txBox16 = slide16.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11), Inches(0.8))
p = txBox16.text_frame.paragraphs[0]
p.text = "16. Limitations & Future Work"
p.font.size = Pt(22)
p.font.bold = True
p.font.color.rgb = DARK_NAVY

box16_body = slide16.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(11.5), Inches(5.2))
tf16 = box16_body.text_frame
tf16.word_wrap = True

lim_bullets = [
    ("Key Limitations of Current Study:", True, DARK_NAVY, 13),
    ("• Single Seed Evaluation: Metrics represent a single training run (seed 42); lacks confidence intervals and multi-seed significance tests.", False, TEXT_DARK, 11),
    ("• Heuristic & Overlapping Buckets: Query breakdown uses keyword pattern heuristics; buckets overlap heavily and correlate with caption length.", False, TEXT_DARK, 11),
    ("• Coarse 7×7 Spatial Grid: ResNet-50 layer 4 produces 49 coarse patches (32×32 px each); small objects often blend across grid boundaries.", False, TEXT_DARK, 11),
    ("• Frozen Vision Backbone: ResNet-50 was not fine-tuned end-to-end on image-text pairs.", False, TEXT_DARK, 11),
    ("• Image-to-Text Asymmetry: L2 underperforms G on image-to-text; cause remains an untested hypothesis.", False, TEXT_DARK, 11),
    ("• Untested H3: L1 was not evaluated on real data, leaving equal-weight vs learned-weight comparison unresolved.", False, RED_WARN, 11),
    ("", False, TEXT_DARK, 4),
    ("Promising Directions for Future Work:", True, DARK_NAVY, 13),
    ("• Deeper cross-modal attention transformers (e.g., learned cross-attention instead of static MaxSim).", False, TEXT_DARK, 11),
    ("• Higher-resolution feature maps (e.g., 14×14 grid) or object-proposal feature extractors.", False, TEXT_DARK, 11),
    ("• End-to-end fine-tuning of vision encoders with contrastive pretraining.", False, TEXT_DARK, 11),
]
for i, (txt, bold, col, sz) in enumerate(lim_bullets):
    p = tf16.paragraphs[0] if i == 0 else tf16.add_paragraph()
    p.text = txt
    p.font.bold = bold
    p.font.color.rgb = col
    p.font.size = Pt(sz)

# ---------------------------------------------------------------------------
# Slide 17: Team Contributions & AI Disclosure — Balanced & Honest
# ---------------------------------------------------------------------------
slide17 = prs.slides[16]
for shape in list(slide17.shapes):
    remove_shape(shape)

txBox17 = slide17.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11), Inches(0.8))
p = txBox17.text_frame.paragraphs[0]
p.text = "17. Team Contributions & Project Ownership"
p.font.size = Pt(22)
p.font.bold = True
p.font.color.rgb = DARK_NAVY

box17_body = slide17.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(11.5), Inches(5.2))
tf17 = box17_body.text_frame
tf17.word_wrap = True

contrib_items = [
    ("Division of Work Across Project Lifecycle:", True, DARK_NAVY, 13),
    ("• Person A (Abhyudaya Hegde - Pipeline & Data Lead):", True, TEAL_BLUE, 11),
    ("    - Repository setup, interface contracts, and Git workflow coordination (A1).", False, TEXT_DARK, 10),
    ("    - Flickr30k data download, Karpathy split parsing, GloVe matrix, vocabulary building (A2, A3).", False, TEXT_DARK, 10),
    ("    - ResNet-50 region feature extraction pipeline (A4).", False, TEXT_DARK, 10),
    ("    - Retrieval evaluation pipeline with chunked scoring and rank computation (A5).", False, TEXT_DARK, 10),
    ("    - Query-difficulty bucket analysis and heuristic rule implementation (A6).", False, TEXT_DARK, 10),
    ("• Person B (Collaborator - Models, Demo & Presentation Lead):", True, TEAL_BLUE, 11),
    ("    - Model architecture implementation: ImageHead, TextEncoder, GlobalScorer, LateInteraction (B1).", False, TEXT_DARK, 10),
    ("    - Loss implementations: symmetric InfoNCE and VSE++ hinge loss (B2).", False, TEXT_DARK, 10),
    ("    - Training pipeline design: AdamW optimizer, cosine schedule, checkpointing (B3).", False, TEXT_DARK, 10),
    ("    - Gradio web demo and CPU asset packaging (B6).", False, TEXT_DARK, 10),
    ("    - Initial presentation deck drafting and recording script preparation (B7, B8).", False, TEXT_DARK, 10),
    ("• Joint Collaboration & AI Assistant Disclosure:", True, DARK_NAVY, 11),
    ("    - Joint analysis of evaluation findings and hypothesis validation.", False, TEXT_DARK, 10),
    ("    - AI coding assistance (Google Antigravity / Gemini) was used for boilerplate scaffolding, verification scripting, and slide formatting; all formulations and verified numbers were human-audited.", False, GRAY_TEXT, 9),
]
for i, (txt, bold, col, sz) in enumerate(contrib_items):
    p = tf17.paragraphs[0] if i == 0 else tf17.add_paragraph()
    p.text = txt
    p.font.bold = bold
    p.font.color.rgb = col
    p.font.size = Pt(sz)


# ---------------------------------------------------------------------------
# Add Query-Difficulty Slide (Bucket Analysis) as Slide 19
# ---------------------------------------------------------------------------
slide_bucket = prs.slides.add_slide(prs.slide_layouts[6]) # blank layout

tbox = slide_bucket.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.5), Inches(0.8))
p = tbox.text_frame.paragraphs[0]
p.text = "13. Query-Difficulty Analysis: Testing Hypothesis H2"
p.font.size = Pt(22)
p.font.bold = True
p.font.color.rgb = DARK_NAVY

p_sub = tbox.text_frame.add_paragraph()
p_sub.text = "Recall@10 across heuristic query categories (5,000 test captions, Flickr30k)"
p_sub.font.size = Pt(13)
p_sub.font.color.rgb = TEAL_BLUE

# Table
table_b_shape = slide_bucket.shapes.add_table(7, 5, Inches(0.8), Inches(1.35), Inches(6.8), Inches(2.7))
tb = table_b_shape.table
tb.columns[0].width = Inches(2.2)
tb.columns[1].width = Inches(1.3)
tb.columns[2].width = Inches(1.1)
tb.columns[3].width = Inches(1.1)
tb.columns[4].width = Inches(1.1)

headers_b = ["Query Category", "Count (N)", "G R@10", "L2 R@10", "Delta (L2-G)"]
for col_idx, h in enumerate(headers_b):
    cell = tb.cell(0, col_idx)
    cell.text = h
    cell.fill.solid()
    cell.fill.fore_color.rgb = DARK_NAVY
    cell.text_frame.paragraphs[0].font.color.rgb = WHITE
    cell.text_frame.paragraphs[0].font.bold = True
    cell.text_frame.paragraphs[0].font.size = Pt(11)
    cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

data_b = [
    ["Short (<= 8 words)", "1,148", "65.4%", "65.4%", "0.0 pp"],
    ["Long (>= 12 words)", "2,447", "72.6%", "76.3%", "+3.7 pp"],
    ["Multi-Object (and, with...)", "2,329", "70.7%", "74.8%", "+4.1 pp"],
    ["Spatial (next to, under...)", "619", "68.5%", "73.2%", "+4.7 pp"],
    ["Counting (two, three...)", "1,364", "68.5%", "71.8%", "+3.3 pp"],
    ["All Captions", "5,000", "70.5%", "72.7%", "+2.2 pp"],
]
for row_idx, row in enumerate(data_b):
    for col_idx, val in enumerate(row):
        cell = tb.cell(row_idx + 1, col_idx)
        cell.text = val
        cell.text_frame.paragraphs[0].font.size = Pt(10)
        cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        if row_idx in (1, 2, 3):
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(235, 245, 255)
            if col_idx == 4:
                cell.text_frame.paragraphs[0].font.bold = True
                cell.text_frame.paragraphs[0].font.color.rgb = RGBColor(0, 100, 180)

# Narrative
narrative_box = slide_bucket.shapes.add_textbox(Inches(8.0), Inches(1.35), Inches(4.7), Inches(5.3))
tfn2 = narrative_box.text_frame
tfn2.word_wrap = True

narrative_points = [
    ("Exploratory Support for Hypothesis H2:", True, DARK_NAVY, 13),
    ("Where does word-to-region matching actually help?", False, TEAL_BLUE, 11),
    ("", False, TEXT_DARK, 4),
    ("1. Gains Concentrated on Compositional Queries:", True, TEXT_DARK, 11),
    ("• Spatial descriptions (+4.7 pp) and Multi-object queries (+4.1 pp) show the largest improvements over G.", False, TEXT_DARK, 10),
    ("• Grounding individual words directly into spatial patches prevents dilution from multiple objects in one scene.", False, TEXT_DARK, 10),
    ("", False, TEXT_DARK, 4),
    ("2. Zero Advantage on Short Queries (0.0 pp Delta):", True, TEXT_DARK, 11),
    ("• On captions with <= 8 words, both G and L2 achieve identical 65.4% R@10.", False, TEXT_DARK, 10),
    ("• When queries represent a single salient concept, global vectors already summarize the scene effectively.", False, TEXT_DARK, 10),
    ("", False, TEXT_DARK, 4),
    ("Methodological Limitations to Note:", True, RED_WARN, 10),
    ("• Buckets are based on heuristic keyword matching and overlap heavily.", False, GRAY_TEXT, 9),
    ("• Results represent one training run (seed 42) without confidence intervals.", False, GRAY_TEXT, 9),
]
for i, (txt, bold, col, sz) in enumerate(narrative_points):
    p = tfn2.paragraphs[0] if i == 0 else tfn2.add_paragraph()
    p.text = txt
    p.font.bold = bold
    p.font.color.rgb = col
    p.font.size = Pt(sz)


# ---------------------------------------------------------------------------
# Reorder Slide Elements in prs.slides._sldIdLst so Slide 19 moves to Index 13
# ---------------------------------------------------------------------------
# Current slides: 0..18 (19 total)
# slide 18 is our bucket slide. We insert it at index 13 (right after slide 12/Results at index 12).
slide_list = prs.slides._sldIdLst
bucket_elem = slide_list[18]
slide_list.insert(13, bucket_elem)
print("Reordered slides so Bucket Analysis is Slide 14!")

# ---------------------------------------------------------------------------
# Renumber Footers & Slide Titles Across All 19 Slides
# ---------------------------------------------------------------------------
# Expected Titles & Numbering:
# 1. Title (Fine-Grained...)
# 2. 1. Problem
# 3. 2. Original Paper
# 4. 3. Limitation of a Global Representation
# 5. 4. Proposed Idea
# 6. 5. Dataset & Preprocessing
# 7. 6. Architecture
# 8. 7. G - Global Baseline
# 9. 8. L1 - Equal-Weight Local Matching
# 10. 9. L2 - Learned Word Importance
# 11. 10. Training & Evaluation
# 12. 11. Hypotheses
# 13. 12. Results
# 14. 13. Query-Difficulty Analysis: Testing Hypothesis H2
# 15. 14. Heatmap & Interpretability
# 16. 15. Live Demo
# 17. 16. Limitations & Future Work
# 18. 17. Team Contributions & Project Ownership
# 19. Final Takeaway (18/19)

TOTAL_SLIDES = 19
for idx, s in enumerate(prs.slides):
    slide_num = idx + 1
    # Check footers and update "X/18" or "X/19"
    footer_text = f"{slide_num}/{TOTAL_SLIDES}"
    has_footer = False
    for shape in s.shapes:
        if shape.has_text_frame:
            txt = shape.text_frame.text.strip()
            # If matches pattern like "13/18" or "14/19"
            if len(txt) <= 6 and "/" in txt and txt.replace("/", "").isdigit():
                shape.text_frame.text = footer_text
                shape.text_frame.paragraphs[0].font.size = Pt(9)
                shape.text_frame.paragraphs[0].font.color.rgb = GRAY_TEXT
                has_footer = True
            # Update slide title prefix numbering if needed
            if idx == 14: # Heatmap
                if "13. Heatmap" in txt:
                    shape.text_frame.text = txt.replace("13. Heatmap", "14. Heatmap")
            elif idx == 15: # Demo
                if "14. Live Demo" in txt:
                    shape.text_frame.text = txt.replace("14. Live Demo", "15. Live Demo")
            elif idx == 16: # Limitations
                if "15. Limitations" in txt:
                    shape.text_frame.text = txt.replace("15. Limitations", "16. Limitations")
            elif idx == 17: # Contributions
                if "16. Person B" in txt or "16. Team" in txt:
                    shape.text_frame.text = "17. Team Contributions & Project Ownership"
    
    # If no footer found on slide, add one
    if not has_footer and slide_num > 1:
        ft_box = s.shapes.add_textbox(Inches(11.8), Inches(7.0), Inches(1.2), Inches(0.3))
        ft_box.text_frame.text = footer_text
        ft_box.text_frame.paragraphs[0].font.size = Pt(9)
        ft_box.text_frame.paragraphs[0].font.color.rgb = GRAY_TEXT

prs.save(OUT_PPTX)
print(f"Successfully generated {OUT_PPTX} with {len(prs.slides)} slides perfectly formatted and numbered!")
