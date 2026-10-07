# Demo package

The final demo package is produced by `prepare_demo.py` after real training.
It contains only the model checkpoint, vocabulary, projected 7x7x256 gallery
features, gallery image names, and thumbnails.

This keeps runtime CPU-only and avoids requiring the full Flickr30k dataset.
