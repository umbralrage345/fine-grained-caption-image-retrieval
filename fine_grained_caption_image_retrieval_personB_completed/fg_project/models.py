"""Models for fine-grained caption-image retrieval.

G, L1, L2 (and optional L3) share identical encoders; only the scoring rule differs.

Interface (matches docs/interfaces.md):
    encode_images(regions)  (B, 49, 2048) -> (B, 49, dim)
    encode_text(ids, mask)  (B, T), (B, T) -> (B, T, dim)   [pads are exactly zero]
    score(txt, mask, img)   -> (captions x images) similarity matrix

Mask convention: True = real word. Real words must be a prefix of each row
(real, real, ..., pad, pad), which is what the preprocessing produces.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

SCORERS = ("g", "l1", "l2", "l3")


class FineGrainedRetrievalModel(nn.Module):
    def __init__(self, vocab_size, glove_weights=None, dropout=0.1, dim=256,
                 cap_chunk=64, img_chunk=256):
        super().__init__()
        assert dim % 2 == 0, "dim must be even (bidirectional GRU)"
        self.dim = dim
        self.cap_chunk = cap_chunk  # default chunk sizes for scoring
        self.img_chunk = img_chunk

        # image head: shared 2048 -> dim projection + learned position embedding
        self.image_projection = nn.Linear(2048, dim)
        self.image_position = nn.Parameter(torch.zeros(1, 49, dim))
        nn.init.normal_(self.image_position, std=0.02)

        # text encoder: GloVe-initialised trainable embedding + BiGRU
        if glove_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(
                torch.as_tensor(glove_weights, dtype=torch.float32),
                freeze=False, padding_idx=0)
        else:
            self.embedding = nn.Embedding(vocab_size, 300, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(300, dim // 2, num_layers=1, batch_first=True, bidirectional=True)

        # L2: one scalar importance logit per word
        self.word_importance = nn.Linear(dim, 1)

    # ------------------------------------------------------------------ encoders
    def encode_images(self, regions):
        if regions.ndim != 3 or regions.shape[1:] != (49, 2048):
            raise ValueError(f"Expected (B, 49, 2048), got {tuple(regions.shape)}")
        x = self.image_projection(regions) + self.image_position
        return F.normalize(x, p=2, dim=-1)

    def encode_text(self, ids, mask):
        if ids.ndim != 2 or mask.shape != ids.shape:
            raise ValueError("ids and mask must both have shape (B, T)")
        mask = mask.bool()
        T = ids.size(1)
        # Packed sequences: the backward GRU direction starts at the last REAL word,
        # so padding cannot influence any real word vector.
        lengths = mask.long().sum(1).clamp(min=1)
        x = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        out = F.normalize(out, p=2, dim=-1)
        return out * mask.unsqueeze(-1).to(out.dtype)  # pads -> exactly zero

    # ------------------------------------------------------------------ scorers
    @staticmethod
    def score_g(txt, mask, img):
        m = mask.unsqueeze(-1).to(txt.dtype)
        t = F.normalize((txt * m).sum(1) / m.sum(1).clamp_min(1.0), p=2, dim=-1)
        i = F.normalize(img.mean(1), p=2, dim=-1)
        return t @ i.T

    def word_weights(self, txt, mask):
        """L2 learned importance: softmax over real words only (pads get weight 0)."""
        logits = self.word_importance(txt).squeeze(-1).masked_fill(~mask.bool(), -1e9)
        return torch.softmax(logits, dim=-1)

    @staticmethod
    def _best_region_sims(txt, img):
        """txt (t,w,d), img (i,r,d) -> (t,w,i): best region cosine for every word."""
        t, w, d = txt.shape
        i, r, _ = img.shape
        sims = (txt.reshape(t * w, d) @ img.reshape(i * r, d).T).view(t, w, i, r)
        return sims.max(dim=-1).values

    def score_local(self, txt, mask, img, weighted, cap_chunk=None, img_chunk=None):
        """L1 (weighted=False) / L2 (weighted=True), computed in chunks.

        Never builds the full captions x images x words x regions tensor. Each caption
        chunk is trimmed to its longest real caption.
        """
        cap_chunk = cap_chunk or self.cap_chunk
        img_chunk = img_chunk or self.img_chunk
        mask = mask.bool()
        C, T = mask.shape
        last = (mask.long() * torch.arange(1, T + 1, device=mask.device)).amax(1)  # last real index+1
        rows = []
        for a in range(0, C, cap_chunk):
            m = mask[a:a + cap_chunk]
            t_max = max(int(last[a:a + cap_chunk].max()), 1)
            m, t = m[:, :t_max], txt[a:a + cap_chunk, :t_max]
            if weighted:
                w = self.word_weights(t, m)
            else:
                w = m.to(t.dtype) / m.sum(1, keepdim=True).clamp_min(1).to(t.dtype)
            cols = [torch.einsum("twi,tw->ti", self._best_region_sims(t, img[b:b + img_chunk]), w)
                    for b in range(0, img.size(0), img_chunk)]
            rows.append(torch.cat(cols, dim=1))
        return torch.cat(rows, dim=0)

    def score(self, txt, mask, img, scorer="l2", cap_chunk=None, img_chunk=None):
        scorer = scorer.lower()
        if scorer == "g":
            return self.score_g(txt, mask, img)
        if scorer == "l1":
            return self.score_local(txt, mask, img, False, cap_chunk, img_chunk)
        if scorer == "l2":
            return self.score_local(txt, mask, img, True, cap_chunk, img_chunk)
        if scorer == "l3":  # hybrid: mean of L2 and G
            l2 = self.score_local(txt, mask, img, True, cap_chunk, img_chunk)
            return 0.5 * (l2 + self.score_g(txt, mask, img))
        raise ValueError(f"scorer must be one of {SCORERS}")

    # ------------------------------------------------------------------ helpers
    def similarity(self, ids, mask, regions, scorer="l2"):
        """Training helper: images x captions matrix for B paired (image, caption)."""
        txt = self.encode_text(ids, mask)
        img = self.encode_images(regions)
        return self.score(txt, mask, img, scorer).T

    def forward(self, ids, mask, regions, scorer="l2"):
        return self.similarity(ids, mask, regions, scorer)
