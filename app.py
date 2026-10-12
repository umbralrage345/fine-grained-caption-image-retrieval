"""Live demo (Person B).

    python app.py                          # opens a Gradio page
    python app.py --cli "a man riding a bike"   # no Gradio: prints top-5 ids (debugging)

Needs only demo_assets/ (see scripts/make_demo_assets.py). Runs on CPU.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.data import MAX_LEN, simple_tokenize, tokenize_query
from src.train import load_checkpoint
from src.viz import heatmap_figure, word_region_sims

EXAMPLES = [
    "a man riding a bike",
    "two dogs playing in the snow",
    "a woman holding a baby near a window",
    "a group of people sitting at a table",
    "a boy jumping into a pool",
]


class Retrieval:
    def __init__(self, assets, baseline, main):
        self.assets = Path(assets)
        self.vocab = json.load(open(self.assets / "vocab.json"))
        self.gallery_meta = json.load(open(self.assets / "gallery.json"))
        self.names = {"baseline": baseline, "main": main}
        self.models, self.gallery = {}, {}
        for role, run in self.names.items():
            model, _ = load_checkpoint(self.assets / f"{run}.pt", "cpu")
            self.models[role] = model
            self.gallery[role] = torch.from_numpy(
                np.load(self.assets / f"{run}_gallery.npy").astype(np.float32))

    def has_real_thumb(self, i):
        p = self.assets / "thumbs" / f"{i}.jpg"
        return p.exists()

    def thumb(self, i):
        p = self.assets / "thumbs" / f"{i}.jpg"
        if p.exists():
            return Image.open(p).convert("RGB")
        # Explicit diagnostic placeholder card when real image file is missing locally
        img = Image.new("RGB", (256, 256), (230, 235, 245))
        draw = ImageDraw.Draw(img)
        meta = self.gallery_meta[i]
        fn   = meta['file']
        cap  = meta.get('caption', '')[:75]
        # Header banner
        draw.rectangle([0, 0, 255, 34], fill=(70, 90, 130))
        draw.text((8, 8),  f"Test Gallery #{i}", fill=(255, 255, 255))
        # Filename
        draw.text((8, 42), f"File: {fn[:26]}", fill=(20, 20, 40))
        # Caption preview
        draw.text((8, 62), "Reference caption:", fill=(90, 90, 110))
        mid = 32
        spc = cap.rfind(' ', 0, mid + 5)
        c1 = cap[:spc] if spc > 0 else cap[:30]
        c2 = cap[len(c1):].strip()
        draw.text((8, 80), f'"{c1}', fill=(30, 30, 60))
        draw.text((8, 98), f'{c2[:32]}"', fill=(30, 30, 60))
        # Diagnostic notice
        draw.rectangle([8, 175, 248, 246], outline=(180, 180, 200), fill=(245, 245, 250))
        draw.text((14, 182), "[Diagnostic Placeholder]", fill=(150, 40, 40))
        draw.text((14, 200), "Local .jpg not in demo_assets/", fill=(80, 80, 90))
        draw.text((14, 218), "Retrieval rank & score are real.", fill=(50, 100, 50))
        return img

    @torch.no_grad()
    def top_k(self, role, query, k=5):
        ids, mask = tokenize_query(query, self.vocab)
        model = self.models[role]
        txt = model.encode_text(ids, mask)
        scores = model.score(txt, mask, self.gallery[role])[0]
        vals, idx = scores.topk(k)
        return idx.tolist(), vals.tolist()

    def heatmap(self, query, image_idx):
        ids, mask = tokenize_query(query, self.vocab)
        model = self.models["main"]
        sims, w = word_region_sims(model, ids, mask, self.gallery["main"][image_idx])
        words = (simple_tokenize(query) or ["<unk>"])[:MAX_LEN]
        has_real = self.has_real_thumb(image_idx)
        fig = heatmap_figure(self.thumb(image_idx), words, sims, w)
        if not has_real:
            fig.suptitle("[Diagnostic Notice] Coarse 7x7 spatial feature grid overlay over placeholder card.\n"
                         "Real photograph not present locally; localization is on cached ResNet-50 features.",
                         fontsize=9, color='darkred', y=0.03)
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        import matplotlib.pyplot as plt
        plt.close(fig)
        return img

    def run(self, query):
        query = (query or "").strip()
        if not query:
            return [], [], None
        out = {}
        for role in ("baseline", "main"):
            idx, vals = self.top_k(role, query)
            out[role] = [(self.thumb(i), f"#{r + 1}  score {v:.2f}")
                         for r, (i, v) in enumerate(zip(idx, vals))]
        top1 = self.top_k("main", query, 1)[0][0]
        return out["baseline"], out["main"], self.heatmap(query, top1)


def build_ui(engine):
    import gradio as gr
    with gr.Blocks(title="Fine-grained caption-image retrieval") as demo:
        gr.Markdown("## Caption-image retrieval: global baseline vs word-to-region matching\n"
                    "Type a description. Left: global-embedding baseline. Right: our model, which "
                    "matches each word to its best image region. Below: where the top-1 words matched.")
        box = gr.Textbox(label="Query", placeholder="a man riding a bike next to a train")
        btn = gr.Button("Search", variant="primary")
        with gr.Row():
            g_base = gr.Gallery(label=f"Baseline ({engine.names['baseline']})", columns=5, height=260)
            g_main = gr.Gallery(label=f"Ours ({engine.names['main']})", columns=5, height=260)
        heat = gr.Image(label="Word-to-region alignment for our top-1 result")
        gr.Examples(EXAMPLES, inputs=box)
        btn.click(engine.run, box, [g_base, g_main, heat])
        box.submit(engine.run, box, [g_base, g_main, heat])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="demo_assets")
    ap.add_argument("--baseline", default="g_global")
    ap.add_argument("--main", default="l2_weighted")
    ap.add_argument("--cli", default=None, help="run one query without the web UI")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    engine = Retrieval(args.assets, args.baseline, args.main)
    if args.cli:
        for role in ("baseline", "main"):
            idx, vals = engine.top_k(role, args.cli)
            print(role, engine.names[role], list(zip(idx, [round(v, 3) for v in vals])))
        return
    build_ui(engine).launch(share=args.share)


if __name__ == "__main__":
    main()
