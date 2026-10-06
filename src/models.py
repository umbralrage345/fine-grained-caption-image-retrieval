"""Models (Person B).

Everything outputs L2-normalized vectors, so a dot product is a cosine.

  ImageHead     : 49 region vectors (2048-d) -> 49 vectors (D-d)
  TextEncoder   : word ids -> one contextual vector per word (D-d), BiGRU on GloVe
  GlobalScorer  : mean-pool both sides, one cosine           (baseline "G")
  LateInteraction: each word finds its best region (MaxSim)  ("L1" plain, "L2" learned word weights)
  HybridScorer  : late interaction + global                  ("L3")

Scores are always (num_captions, num_images).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SCORERS = ("global", "late_plain", "late_weighted", "hybrid")


class ImageHead(nn.Module):
    def __init__(self, in_dim=2048, dim=256, num_regions=49, use_pos=True):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        # learned position embedding so the model knows WHERE a region is
        self.pos = nn.Parameter(torch.zeros(num_regions, dim)) if use_pos else None
        if use_pos:
            nn.init.normal_(self.pos, std=0.02)

    def forward(self, regions):                      # (B, P, in_dim)
        x = self.proj(regions)
        if self.pos is not None:
            x = x + self.pos
        return F.normalize(x, dim=-1)                # (B, P, D)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, dim=256, embed_dim=300, glove=None,
                 dropout=0.1, freeze_embeddings=False):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if glove is not None:
            self.embed.weight.data.copy_(torch.as_tensor(glove))
        self.embed.weight.requires_grad = not freeze_embeddings
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(embed_dim, dim // 2, batch_first=True, bidirectional=True)

    def forward(self, ids, mask):                    # (B, T), (B, T)
        T = ids.size(1)
        x = self.drop(self.embed(ids))
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
        out = F.normalize(out, dim=-1)
        return out * mask.unsqueeze(-1)              # padding positions -> zero vectors


class GlobalScorer(nn.Module):
    """Baseline: one vector per side, one cosine."""

    def forward(self, txt, mask, img):               # txt (Bc,T,D) img (Bi,P,D)
        m = mask.unsqueeze(-1).float()
        t = (txt * m).sum(1) / m.sum(1).clamp(min=1)
        t = F.normalize(t, dim=-1)                   # (Bc, D)
        v = F.normalize(img.mean(1), dim=-1)         # (Bi, D)
        return t @ v.t()                             # (Bc, Bi)


class LateInteraction(nn.Module):
    """score(c, i) = sum_words w_t * max_regions cos(word_t, region_p)."""

    def __init__(self, dim=256, learn_word_weights=True):
        super().__init__()
        self.learn = learn_word_weights
        self.word_score = nn.Linear(dim, 1) if learn_word_weights else None

    def word_weights(self, txt, mask):               # -> (Bc, T), sums to 1 over real words
        if self.learn:
            w = self.word_score(txt).squeeze(-1)
            w = w.masked_fill(~mask, -1e4).softmax(-1)
        else:
            w = mask.float() / mask.sum(-1, keepdim=True).clamp(min=1)
        return w

    def forward(self, txt, mask, img):
        sim = torch.einsum("ctd,ipd->citp", txt, img)        # word-region cosines
        maxsim = sim.max(dim=-1).values                      # (Bc, Bi, T)
        w = self.word_weights(txt, mask)                     # (Bc, T)
        return (maxsim * w[:, None, :]).sum(-1)              # (Bc, Bi)


class HybridScorer(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.local = LateInteraction(dim, learn_word_weights=True)
        self.glob = GlobalScorer()

    def word_weights(self, txt, mask):
        return self.local.word_weights(txt, mask)

    def forward(self, txt, mask, img):
        return 0.5 * (self.local(txt, mask, img) + self.glob(txt, mask, img))


def build_scorer(name, dim):
    if name == "global":
        return GlobalScorer()
    if name == "late_plain":
        return LateInteraction(dim, learn_word_weights=False)
    if name == "late_weighted":
        return LateInteraction(dim, learn_word_weights=True)
    if name == "hybrid":
        return HybridScorer(dim)
    raise ValueError(f"unknown scorer '{name}', choose from {SCORERS}")


class Retriever(nn.Module):
    """Image head + text encoder + scorer, behind the interface in docs/interfaces.md."""

    def __init__(self, vocab_size, scorer="late_weighted", dim=256, glove=None,
                 num_regions=49, in_dim=2048, dropout=0.1, use_pos=True,
                 freeze_embeddings=False):
        super().__init__()
        self.scorer_name, self.dim = scorer, dim
        self.image_head = ImageHead(in_dim, dim, num_regions, use_pos)
        self.text_encoder = TextEncoder(vocab_size, dim, glove=glove,
                                        dropout=dropout,
                                        freeze_embeddings=freeze_embeddings)
        self.scorer = build_scorer(scorer, dim)

    def encode_images(self, regions):
        return self.image_head(regions)

    def encode_text(self, ids, mask):
        return self.text_encoder(ids, mask)

    def score(self, txt, mask, img):
        """(Bc, T, D), (Bc, T), (Bi, P, D) -> (Bc, Bi)."""
        return self.scorer(txt, mask, img)

    def similarity(self, regions, ids, mask):
        """Training helper: (B images, B captions) -> S[i, j] = image i vs caption j."""
        img = self.encode_images(regions)
        txt = self.encode_text(ids, mask)
        return self.score(txt, mask, img).t()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
