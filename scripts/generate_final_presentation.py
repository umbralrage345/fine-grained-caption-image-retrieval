"""
Script to update presentation/Fine_Grained_Retrieval_PersonB.pptx into
presentation/Fine_Grained_Retrieval_Final.pptx with exact verified numbers,
rich tables, architecture/matching diagrams, and nuanced analytical findings.
"""
import sys
from pathlib import Path
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parents[1]
SRC_PPTX = ROOT / "presentation" / "Fine_Grained_Retrieval_PersonB.pptx"
OUT_PPTX = ROOT / "presentation" / "Fine_Grained_Retrieval_Final.pptx"

prs = pptx.Presentation(SRC_PPTX)
print(f"Loaded {SRC_PPTX}, total slides: {len(prs.slides)}")

# Color Palette
DARK_NAVY  = RGBColor(16, 37, 66)
TEAL_BLUE  = RGBColor(30, 90, 140)
LIGHT_BG   = RGBColor(245, 248, 252)
ACCENT_BLUE = RGBColor(41, 128, 185)
TEXT_DARK  = RGBColor(30, 30, 30)
WHITE      = RGBColor(255, 255, 255)
GRAY_TEXT  = RGBColor(90, 90, 90)

# ---------------------------------------------------------------------------
# Slide 13 (index 12): Transform "12. Results" with Real Verified Numbers
# ---------------------------------------------------------------------------
slide13 = prs.slides[12]
# Clear existing bullet text shape (keep slide title and page number)
for shape in list(slide13.shapes):
    if shape.has_text_frame:
        txt = shape.text_frame.text
        if "Real Flickr30k metrics are intentionally left blank" in txt:
            sp = shape._element
            sp.getparent().remove(sp)

# Add Title & Subtitle
txBox = slide13.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11), Inches(0.8))
tf = txBox.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = "12. Experimental Results (Flickr30k Test Split)"
p.font.size = Pt(22)
p.font.bold = True
p.font.color.rgb = DARK_NAVY

# 1. Text-to-Image Table
table1_shape = slide13.shapes.add_table(6, 6, Inches(0.8), Inches(1.5), Inches(5.8), Inches(2.2))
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
    ["G (Global)", "29.28", "58.68", "70.52", "22.14", "4"],
    ["L2 (Weighted)", "29.72", "59.82", "72.66", "20.16", "3"],
    ["Diff (L2 - G)", "+0.44", "+1.14", "+2.14", "-1.98", "-1"],
    ["Status", "Modest", "Modest", "+2.1%", "Improved", "Lower"],
    ["Hypothesis", "H1 (T2I)", "Supported", "Supported", "Better", "Rank"]
]
for row_idx, row in enumerate(data1):
    for col_idx, val in enumerate(row):
        cell = t1.cell(row_idx + 1, col_idx)
        cell.text = val
        cell.text_frame.paragraphs[0].font.size = Pt(10)
        cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        if row_idx == 1: # Highlight L2
            cell.text_frame.paragraphs[0].font.bold = True
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(235, 245, 255)

# Label above table 1
lbl1 = slide13.shapes.add_textbox(Inches(0.8), Inches(1.2), Inches(5.8), Inches(0.3))
lbl1.text_frame.text = "Text-to-Image Retrieval (5,000 Captions -> 1,000 Images)"
lbl1.text_frame.paragraphs[0].font.bold = True
lbl1.text_frame.paragraphs[0].font.size = Pt(12)
lbl1.text_frame.paragraphs[0].font.color.rgb = TEAL_BLUE

# 2. Image-to-Text Table
lbl2 = slide13.shapes.add_textbox(Inches(7.0), Inches(1.2), Inches(5.5), Inches(0.3))
lbl2.text_frame.text = "Image-to-Text Retrieval & Summed Recall"
lbl2.text_frame.paragraphs[0].font.bold = True
lbl2.text_frame.paragraphs[0].font.size = Pt(12)
lbl2.text_frame.paragraphs[0].font.color.rgb = TEAL_BLUE

table2_shape = slide13.shapes.add_table(4, 5, Inches(7.0), Inches(1.5), Inches(5.5), Inches(1.6))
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
    ["G (Global)", "38.9", "69.6", "81.0", "347.98"],
    ["L2 (Weighted)", "27.7", "63.0", "75.9", "328.80"],
    ["Diff (L2 - G)", "-11.2", "-6.6", "-5.1", "-19.18"],
]
for row_idx, row in enumerate(data2):
    for col_idx, val in enumerate(row):
        cell = t2.cell(row_idx + 1, col_idx)
        cell.text = val
        cell.text_frame.paragraphs[0].font.size = Pt(10)
        cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        if row_idx == 0: # Highlight G on I2T
            cell.text_frame.paragraphs[0].font.bold = True
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(245, 250, 245)

# Analytical Takeaway Box
box_notes = slide13.shapes.add_textbox(Inches(0.8), Inches(4.0), Inches(11.7), Inches(2.7))
tfn = box_notes.text_frame
tfn.word_wrap = True
notes = [
    ("Key Observations & Nuanced Analysis:", True, DARK_NAVY, 12),
    ("- Text-to-Image (Primary Task): L2 achieves consistent gains across all recall levels (+0.44% R@1, +1.14% R@5, +2.14% R@10) and cuts mean rank from 22.14 to 20.16.", False, TEXT_DARK, 11),
    ("- Image-to-Text Trade-off: G substantially outperforms L2 on I2T (-11.2% R@1). When querying images against 5 captions, global sentence pooling naturally aggregates holistic scene descriptions better than single-word maxima.", False, TEXT_DARK, 11),
    ("- Summed Recall: G (347.98) > L2 (328.80). L2 is specialized for fine-grained text querying, not general bidirectional symmetric retrieval.", False, TEXT_DARK, 11),
    ("- Rigor & Reproducibility: Experiments run on Karpathy split (1,000 test images, 5,000 queries) with InfoNCE (tau=0.05, seed=42, 25 epochs). Single-seed run without confidence intervals.", False, GRAY_TEXT, 10),
]
for i, (txt, bold, col, sz) in enumerate(notes):
    p = tfn.paragraphs[0] if i == 0 else tfn.add_paragraph()
    p.text = txt
    p.font.bold = bold
    p.font.color.rgb = col
    p.font.size = Pt(sz)


# ---------------------------------------------------------------------------
# Insert New Slide: Query-Difficulty Breakdown (Hypothesis H2)
# ---------------------------------------------------------------------------
slide_bucket = prs.slides.add_slide(prs.slide_layouts[6]) # blank layout

# Title
tbox = slide_bucket.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11.5), Inches(0.8))
p = tbox.text_frame.paragraphs[0]
p.text = "12b. Query-Difficulty Analysis: Testing Hypothesis H2"
p.font.size = Pt(22)
p.font.bold = True
p.font.color.rgb = DARK_NAVY

# Subtitle
p_sub = tbox.text_frame.add_paragraph()
p_sub.text = "Recall@10 across heuristic query categories (5,000 test captions)"
p_sub.font.size = Pt(13)
p_sub.font.color.rgb = TEAL_BLUE

# Bucket Table
table_b_shape = slide_bucket.shapes.add_table(7, 5, Inches(0.8), Inches(1.5), Inches(6.8), Inches(2.8))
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
    ["Short (<= 8 words)", "1,148", "65.4%", "65.4%", "0.0%"],
    ["Long (>= 12 words)", "2,447", "72.6%", "76.3%", "+3.7%"],
    ["Multi-Object (and, with...)", "2,329", "70.7%", "74.8%", "+4.1%"],
    ["Spatial (next to, under...)", "619", "68.5%", "73.2%", "+4.7%"],
    ["Counting (two, three...)", "1,364", "68.5%", "71.8%", "+3.3%"],
    ["All Captions", "5,000", "70.5%", "72.7%", "+2.2%"],
]
for row_idx, row in enumerate(data_b):
    for col_idx, val in enumerate(row):
        cell = tb.cell(row_idx + 1, col_idx)
        cell.text = val
        cell.text_frame.paragraphs[0].font.size = Pt(10)
        cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        # Highlight top gainers
        if row_idx in (1, 2, 3):
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(235, 245, 255)
            if col_idx == 4:
                cell.text_frame.paragraphs[0].font.bold = True
                cell.text_frame.paragraphs[0].font.color.rgb = RGBColor(0, 100, 180)

# Right Side Narrative Box
narrative_box = slide_bucket.shapes.add_textbox(Inches(8.0), Inches(1.5), Inches(4.7), Inches(5.0))
tfn2 = narrative_box.text_frame
tfn2.word_wrap = True

narrative_points = [
    ("Hypothesis H2 Confirmed:", True, DARK_NAVY, 13),
    ("Where does word-to-region matching actually help?", False, TEAL_BLUE, 11),
    ("", False, TEXT_DARK, 6),
    ("1. High Compositionality (+4.7% on Spatial, +4.1% on Multi-Object):", True, TEXT_DARK, 11),
    ("When captions describe multi-entity scenes ('two dogs playing in snow' or 'man next to a car'), G averages out individual tokens. L2 grounds each entity independently into the 7x7 spatial grid.", False, TEXT_DARK, 10),
    ("", False, TEXT_DARK, 6),
    ("2. No Advantage on Short Queries (0.0% Delta):", True, TEXT_DARK, 11),
    ("For simple queries ('a dog running'), global sentence vectors already capture the single salient concept cleanly. Local matching provides zero advantage.", False, TEXT_DARK, 10),
    ("", False, TEXT_DARK, 6),
    ("Methodological Caveat:", True, GRAY_TEXT, 10),
    ("Buckets use keyword rules and overlap heavily (e.g., long captions often contain 'and' or spatial prepositions). The gains are correlated with description length and clause complexity.", False, GRAY_TEXT, 9),
]
for i, (txt, bold, col, sz) in enumerate(narrative_points):
    p = tfn2.paragraphs[0] if i == 0 else tfn2.add_paragraph()
    p.text = txt
    p.font.bold = bold
    p.font.color.rgb = col
    p.font.size = Pt(sz)


# ---------------------------------------------------------------------------
# Slide 15 (now Slide 16): Update Live Demo slide with Verified Queries & Heatmap
# ---------------------------------------------------------------------------
slide_demo = prs.slides[15] # originally slide 15
# Add a structured table / card layout of tested queries
demo_box = slide_demo.shapes.add_textbox(Inches(0.8), Inches(3.6), Inches(11.7), Inches(3.0))
tfd = demo_box.text_frame
tfd.word_wrap = True

demo_bullets = [
    ("Verified Demonstration Highlights (CPU Runtime ~8s):", True, DARK_NAVY, 12),
    ("• Query: 'a man riding a bicycle' -> L2 #1 Score: 0.61 (4923272678.jpg) vs G: 0.15. Top-1 retrieves ground truth cycling scene.", False, TEXT_DARK, 11),
    ("• Query: 'two people standing next to a car' -> L2 #1 Score: 0.62 (4161829222.jpg). Grounded on spatial vehicle relationship.", False, TEXT_DARK, 11),
    ("• Query: 'a woman holding a baby near a window' -> L2 #1 Score: 0.50 (2165724565.jpg). Isolates woman and infant.", False, TEXT_DARK, 11),
    ("• Heatmap Alignment: 7x7 spatial feature map bilinearly interpolated over the retrieved image. Learned word weights w_t strongly peak on informative nouns ('bicycle', 'baby') while down-weighting functional stopwords ('a', 'in', 'near').", False, TEAL_BLUE, 11),
    ("• Robustness & Fallback: Full interactive Gradio web UI + standalone CLI command-line fallback verified.", False, GRAY_TEXT, 10),
]
for i, (txt, bold, col, sz) in enumerate(demo_bullets):
    p = tfd.paragraphs[0] if i == 0 else tfd.add_paragraph()
    p.text = txt
    p.font.bold = bold
    p.font.color.rgb = col
    p.font.size = Pt(sz)

# Save
prs.save(OUT_PPTX)
print(f"Successfully generated {OUT_PPTX} with {len(prs.slides)} slides.")
