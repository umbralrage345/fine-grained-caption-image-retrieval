# model.py — stub for Person B
# Person B owns this file. Person A's evaluator imports RetrievalModel from here.
# Shape contracts: see docs/interfaces.md

"""
src/model.py  (Person B — Tasks B1, B2)
-----------------------------------------
Placeholder so Person A's evaluator can import RetrievalModel without errors.
Person B replaces this file with the real implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RetrievalModel(nn.Module):
    """
    Full retrieval model wrapper.

    Encoders:
      encode_images(regions: Tensor (B,49,2048)) -> (B,49,256)
      encode_text(ids: Tensor (B,T), mask: Tensor (B,T,bool)) -> (B,T,256)

    Scorers (set via cfg.scorer):
      'global'     -> G
      'l1_maxsim'  -> L1
      'l2_weighted'-> L2
      'l3_hybrid'  -> L3

    score(text_vecs, mask, image_vecs) -> (captions, images)

    train_similarity(images, ids, mask) -> (images, captions)  [for loss]
    """

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("Person B: implement RetrievalModel in src/model.py")

    def encode_images(self, regions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode_text(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def score(
        self,
        text_vecs: torch.Tensor,
        mask: torch.Tensor,
        image_vecs: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError
