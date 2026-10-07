"""CPU Gradio demo for fine-grained caption-image retrieval.

The demo uses a compact precomputed gallery: projected ResNet regions in
``demo_assets/gallery_features.npy`` plus thumbnails. It does not require the
raw Flickr30k feature files at runtime.

Launch:
    python app.py

CLI smoke/debug:
    python app.py --cli "a man riding a bicycle"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models import FineGrainedRetrievalModel
from viz import encode_query, load_checkpoint, load_vocab, word_region_details, make_heatmaps

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "demo_assets"
DEFAULT_EXAMPLES = [
    "a man riding a bicycle",
    "two people standing next to a car",
    "a dog running through the grass",
]


class RetrievalDemo:
    def __init__(self, assets: Path = ASSETS, device: str = "cpu"):
        self.assets = Path(assets)
        self.device = device
        with open(self.assets / "gallery_images.json", encoding="utf-8") as f:
            self.gallery_images = json.load(f)
        self.gallery = np.load(self.assets / "gallery_features.npy", mmap_mode="r")
        self.vocab, self.inv_vocab = load_vocab(self.assets / "vocab.json")
        self.model, self.ck = load_checkpoint(self.assets / "checkpoint.pt", len(self.vocab), device)
        if self.gallery.ndim != 3 or self.gallery.shape[1:] != (49, 256):
            raise ValueError(f"gallery_features.npy must have shape (N,49,256), got {self.gallery.shape}")
        if len(self.gallery_images) != len(self.gallery):
            raise ValueError("gallery image list and feature count differ")

    @torch.no_grad()
    def search(self, query: str, scorer: str = "l2", top_k: int = 5):
        ids, mask, _ = encode_query(query, self.vocab)
        txt = self.model.encode_text(ids.to(self.device), mask.to(self.device))
        gallery = torch.from_numpy(np.asarray(self.gallery, dtype=np.float32)).to(self.device)
        if scorer == "g":
            img = torch.nn.functional.normalize(gallery.mean(1), p=2, dim=-1)
            text = torch.nn.functional.normalize((txt * mask.unsqueeze(-1).to(txt.dtype)).sum(1) /
                                                 mask.sum(1, keepdim=True).clamp_min(1).to(txt.dtype), p=2, dim=-1)
            scores = (text @ img.T)[0]
        else:
            scores = self.model.score(txt, mask.to(self.device), gallery, scorer, cap_chunk=1, img_chunk=256)[0]
        vals, idx = torch.topk(scores, k=min(top_k, len(self.gallery)))
        return [(int(i), float(v)) for i, v in zip(idx.cpu(), vals.cpu())]

    def _image_path(self, idx: int):
        p = Path(self.gallery_images[idx])
        if not p.is_absolute():
            p = self.assets / "thumbnails" / p.name
        return p

    def results(self, query: str, scorer: str):
        rows = self.search(query, scorer, 5)
        return [(str(self._image_path(i)), f"{self.gallery_images[i]} | score={s:.4f}") for i, s in rows]

    def heatmap(self, query: str):
        rows = self.search(query, "l2", 1)
        if not rows:
            return None
        idx, _ = rows[0]
        ids, mask, _ = encode_query(query, self.vocab)
        details = word_region_details(self.model, ids, mask,
                                      np.asarray(self.gallery[idx], dtype=np.float32), self.device)
        words = [self.inv_vocab.get(int(i), "<unk>") for i, keep in zip(ids[0].tolist(), mask[0].tolist()) if keep]
        details["words"] = words
        fig, _ = make_heatmaps(self._image_path(idx), words, details["maps"], details["weights"], 4)
        return fig


def build_ui(demo: RetrievalDemo):
    import gradio as gr

    with gr.Blocks(title="Fine-Grained Caption-Image Retrieval") as ui:
        gr.Markdown("# Fine-Grained Caption-Image Retrieval\nCompare the global **G** baseline with local word-to-region **L2** retrieval.")
        query = gr.Textbox(label="Caption query", placeholder="Describe the image you want to retrieve")
        gr.Examples(DEFAULT_EXAMPLES, inputs=query, label="Example queries")
        with gr.Row():
            g_btn = gr.Button("Search with G")
            l2_btn = gr.Button("Search with L2", variant="primary")
            heat_btn = gr.Button("Show L2 heatmap")
        g_out = gr.Gallery(label="Top-5 G results", columns=5, height="auto", object_fit="contain")
        l2_out = gr.Gallery(label="Top-5 L2 results", columns=5, height="auto", object_fit="contain")
        heat_out = gr.Plot(label="L2 word-to-region heatmap")
        g_btn.click(lambda q: demo.results(q, "g"), query, g_out)
        l2_btn.click(lambda q: demo.results(q, "l2"), query, l2_out)
        heat_btn.click(demo.heatmap, query, heat_out)
    return ui


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cli", help="print top-5 results for one query instead of launching Gradio")
    p.add_argument("--assets", default=str(ASSETS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--share", action="store_true")
    args = p.parse_args()
    demo = RetrievalDemo(Path(args.assets), args.device)
    if args.cli:
        for scorer in ("g", "l2"):
            print(f"\n{scorer.upper()} — {args.cli}")
            for rank, (idx, score) in enumerate(demo.search(args.cli, scorer), 1):
                print(f"{rank}. {demo.gallery_images[idx]}  score={score:.4f}")
        return
    ui = build_ui(demo)
    ui.launch(share=args.share)


if __name__ == "__main__":
    main()
