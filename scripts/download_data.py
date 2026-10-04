"""
scripts/download_data.py
------------------------
Instructions and helpers for downloading:
  - Flickr30k images
  - Karpathy split JSON
  - GloVe 6B 300-d vectors

Run this on a Kaggle notebook with GPU/internet enabled.
Both teammates must use the same source so feature indices match.
"""

import os
import argparse

INSTRUCTIONS = """
=== Data Download Instructions ===

1. Flickr30k Images
   Option A (Kaggle dataset):
     kaggle datasets download -d hsankesara/flickr-image-dataset
     unzip flickr-image-dataset.zip -d data/flickr30k_images/

   Option B (HuggingFace):
     pip install datasets
     python -c "from datasets import load_dataset; ds = load_dataset('nlphuji/flickr30k'); ..."

2. Karpathy Split JSON
   wget https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip
   unzip caption_datasets.zip
   mv dataset_flickr30k.json data/

3. GloVe 6B 300-d vectors
   wget http://nlp.stanford.edu/data/glove.6B.zip
   unzip glove.6B.zip
   mv glove.6B.300d.txt data/

After downloading, verify:
  - data/flickr30k_images/  (should contain ~31,000 .jpg files)
  - data/dataset_flickr30k.json
  - data/glove.6B.300d.txt
"""

def verify_downloads(data_dir: str = "data") -> bool:
    checks = {
        "Flickr30k images dir": os.path.isdir(os.path.join(data_dir, "flickr30k_images")),
        "Karpathy split JSON":  os.path.isfile(os.path.join(data_dir, "dataset_flickr30k.json")),
        "GloVe vectors":        os.path.isfile(os.path.join(data_dir, "glove.6B.300d.txt")),
    }
    all_ok = True
    for name, ok in checks.items():
        status = "✓" if ok else "✗ MISSING"
        print(f"  {status}  {name}")
        if not ok:
            all_ok = False
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data download helper")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--verify", action="store_true", help="Verify downloads only")
    args = parser.parse_args()

    print(INSTRUCTIONS)
    if args.verify:
        print("Verifying downloads...")
        ok = verify_downloads(args.data_dir)
        if ok:
            print("\nAll data files found. Ready to preprocess.")
        else:
            print("\nSome files are missing. Follow the instructions above.")
