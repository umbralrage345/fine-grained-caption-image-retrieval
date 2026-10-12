# Model interfaces

- `encode_images(regions)`: `(B,49,2048) -> (B,49,256)`
- `encode_text(ids, mask)`: token IDs + mask -> `(B,T,256)`
- `score(txt, mask, img)`: returns `(num_captions,num_images)` similarity scores

All real image-region and word vectors are L2-normalized. Padding text positions are zero and do not contribute to scoring.
