# Presentation Speaker Notes (5–7 Minute Script)

**Course:** UE24CS352A Machine Learning Mini-Project  
**Title:** Fine-Grained Caption-Image Retrieval via Word-to-Region Matching  
**Authors:** Person A (Abhyudaya Hegde) & Person B  
**Target Deck:** `presentation/Fine_Grained_Retrieval_Final.pptx` (19 Slides)  
**Estimated Presentation Duration:** ~6.0 Minutes (Leaving 4 Minutes for Q&A)  

---

## Slide-by-Slide Delivery Script

### Slide 1: Title & Overview (25s)
> "Good morning faculty and evaluation committee. Today we present our mini-project on *Fine-Grained Caption-Image Retrieval*, addressing the bottleneck of global image-caption embeddings using token-level word-to-region late interaction on Flickr30k. I am presenting the model architecture, empirical results, and our live demonstration on behalf of our team."

### Slides 2–4: Problem Statement & Motivation (50s)
> "In neural image-text retrieval, standard architectures embed the entire image into one vector and the entire sentence into another, taking their cosine similarity. As Qian & Lamberti noted in their Stanford CS229 paper, global embeddings struggle on multi-object, spatial, or long compositional captions—such as *'a man riding a bicycle next to a train'*. The single vector forces a bottleneck where salient object details are diluted by background elements. Our approach eliminates this bottleneck by matching individual words directly to spatial image regions."

### Slides 5–7: Dataset & System Architecture (50s)
> "We evaluated on Flickr30k using Karpathy's split: 29,000 train, 1,014 validation, and 1,000 test images with 5 reference captions each (5,000 test queries). For visual features, we freeze an ImageNet-pretrained ResNet-50 up to layer 4, extracting a 7×7 spatial grid—yielding 49 region vectors of dimension 2048. We project these via an `ImageHead` to 256 dimensions with learned 2D positional embeddings. On the text side, captions are tokenized and passed through a 300-d GloVe embedding layer into a bidirectional GRU with 128 hidden units per direction, producing contextual word vectors in the same 256-d space."

### Slides 8–10: Models (G vs. L1 vs. L2) (50s)
> "We examine three scoring formulations over the same backbone encoders:
> 1. **G (Global Baseline):** Averages the 49 region vectors and sentence word vectors into single embeddings, computing their cosine.
> 2. **L1 (Unweighted Local):** Each word vector takes its maximum cosine similarity across all 49 image regions, and scores are averaged uniformly across words.
> 3. **L2 (Our Main Model):** Uses the same MaxSim region operator, but introduces a learned linear projection layer with masked softmax to assign importance weights $w_t$ to each word, prioritizing salient semantic nouns like *'bicycle'* or *'baby'* over functional stopwords."

### Slides 11–12: Training & Hypotheses (35s)
> "Both G and L2 were trained on real Flickr30k data for 25 epochs using symmetric InfoNCE loss at temperature 0.05 and AdamW with cosine annealing (seed 42).
> We formulated three hypotheses:
> - **H1:** Local matching (L2) will improve Recall@K over G on text-to-image queries.
> - **H2:** Gains will be larger on compositional (long, multi-object, spatial) queries.
> - **H3:** Learned weights (L2) will outperform uniform weights (L1).
> As an upfront methodological note: H1 and H2 were evaluated on real data. H3 is **not tested** in our final results because L1 lacks a verified real-data run."

### Slide 13: Experimental Results (Main Retrieval Benchmark) (55s)
> "Examining our verified benchmark numbers on the 1,000-image test gallery:
> - On our primary task, **Text-to-Image retrieval**, L2 demonstrates modest, consistent gains across all recall levels: R@1 increases by +0.44 percentage points (29.28% to 29.72%), R@5 by +1.14 percentage points (58.68% to 59.82%), and R@10 improves by +2.14 percentage points (70.52% to 72.66%). The mean retrieval rank improves from 22.14 down to 20.16. This provides empirical support for H1 on text querying.
> - However, looking honestly at **Image-to-Text retrieval**, G substantially outperforms L2 (R@1 of 38.9% vs 27.7%), resulting in a higher summed recall for G (347.98 vs 328.80).
> Why does this occur? One untested hypothesis is that when querying an image against 5 candidate captions, global sentence pooling naturally aggregates holistic scene descriptions better than an asymmetric word-level maximum operator. L2 is an asymmetric mechanism designed for text querying."

### Slide 14: Query-Difficulty Analysis (Testing Hypothesis H2) (45s)
> "To understand where word-to-region matching helps, we segmented the 5,000 test queries into heuristic buckets:
> - On **Short captions (≤ 8 words)**, L2 and G perform identically at 65.4% R@10 (0.0 pp delta). When a query has a single salient concept, global vectors already summarize it effectively.
> - In contrast, on **Long captions (≥ 12 words)**, L2 achieves 76.3% (+3.7 pp over G).
> - On **Multi-object queries**, L2 achieves 74.8% (+4.1 pp over G).
> - On **Spatial relations** (*'next to'*, *'under'*), L2 reaches 73.2% (+4.7 pp over G).
> While the heuristic buckets overlap and come from one run without confidence intervals, these results provide exploratory support for Hypothesis H2."

### Slides 15–16: Heatmap Diagnostic & Live Demo (50s)
> "Our application packages the retrieval pipeline into a CPU-compatible Gradio interface.
> On tested queries like *'a man riding a bicycle'*, L2 returns the ground-truth cycling image at Rank 1.
> Note on scores: L2's raw scores (~0.60) and G's raw scores (~0.15) represent different mathematical operations (sum of MaxSims vs. cosine between averages) and must not be compared as measures of confidence.
> Below the gallery, our diagnostic heatmap displays word-to-region similarities on the coarse 7×7 feature grid, confirming that learned attention weights $w_t$ peak on content nouns."

### Slides 17–19: Limitations, Contributions & Conclusion (45s)
> "To conclude with academic honesty: our study is limited by single-seed evaluation, a frozen coarse 7×7 vision backbone, untested H3, and weaker image-to-text retrieval. Both team members contributed across the pipeline, with Person A leading data and evaluation, Person B leading models and demo, and pair-programming assistance from Antigravity. Thank you, and we welcome your questions."

---

## Anticipated Faculty Q&A & Defenses

### Q1: Why do L2's raw similarity scores appear higher than G's?
**Answer:** "The raw score scales are not comparable because their scoring functions differ mathematically. G computes the cosine between two averaged vectors—averaging across 49 diverse spatial regions pulls the mean vector toward the center, resulting in small cosines (~0.15). L2 takes the *maximum* cosine per word across regions, so each word selects its most aligned spatial patch, yielding higher sum totals (~0.60). We must compare relative rankings (Recall@K and mean rank), not raw score magnitudes."

### Q2: Why did L2 underperform G on Image-to-Text retrieval?
**Answer:** "In text-to-image, every query word actively searches for an image patch. In image-to-text, an image must score against 5 full captions. Because Flickr30k reference captions describe the overall image scene, global mean-pooling acts as an effective semantic ensemble. L2's asymmetric word-to-region MaxSim was trained for text querying. This explanation remains an untested hypothesis, as we did not train a bidirectional cross-attention model."

### Q3: Why is Hypothesis H3 marked as not tested?
**Answer:** "Hypothesis H3 compares learned word weights (L2) against equal word weights (L1). In our project handoff, L1 was not trained on real Flickr30k data. We chose to report H3 as not tested rather than claiming that qualitative heatmap attention proves a quantitative advantage over an equal-weight model."

### Q4: Why weren't multi-seed confidence intervals computed?
**Answer:** "Due to Kaggle GPU time constraints during the mini-project timeline, training was conducted for 25 epochs using a single seeded run (seed 42). In future work, 3-seed or 5-seed cross-validation would be necessary to establish formal statistical significance."
