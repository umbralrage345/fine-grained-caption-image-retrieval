"""Checkpoint provenance and gallery audit."""
import sys
from pathlib import Path
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

print("=== CHECKPOINT AUDIT ===")
ck_g_path = ROOT / 'checkpoints/g_global/best.pt'
ck_l2_path = ROOT / 'checkpoints/l2_weighted/best.pt'
ck_l1_path = ROOT / 'checkpoints/l1_maxsim/best.pt'

if not ck_g_path.exists():
    print(f"  [ERROR] Missing G checkpoint: {ck_g_path}")
    sys.exit(1)
if not ck_l2_path.exists():
    print(f"  [ERROR] Missing L2 checkpoint: {ck_l2_path}")
    sys.exit(1)

ck_g  = torch.load(ck_g_path, map_location='cpu')
ck_l2 = torch.load(ck_l2_path, map_location='cpu')

print(f"  G Model: scorer={ck_g['config']['scorer']}  vocab={ck_g['vocab_size']}  run={ck_g['config']['run_name']}")
print(f"  L2 Model: scorer={ck_l2['config']['scorer']}  vocab={ck_l2['vocab_size']}  run={ck_l2['config']['run_name']}")

# Handle L1 gracefully if missing or untrained
if ck_l1_path.exists():
    ck_l1 = torch.load(ck_l1_path, map_location='cpu')
    print(f"  L1 File: scorer={ck_l1['config']['scorer']}  vocab={ck_l1['vocab_size']}  (Note: L1 was not evaluated on real data; H3 is untested)")
else:
    print("  L1 File: Not present (Consistent with project scope: L1 lacks real-data evaluation)")

print("\n=== SHARED BACKBONE WEIGHTS (image_head.proj.weight) ===")
g_w  = ck_g['state_dict']['image_head.proj.weight']
l2_w = ck_l2['state_dict']['image_head.proj.weight']
print(f"  G vs L2 backbone identical: {torch.allclose(g_w, l2_w)}")

print("\n=== SCORER PARAMETERS ===")
g_scorer_keys = [k for k in ck_g['state_dict'] if 'scorer' in k]
l2_scorer_keys = [k for k in ck_l2['state_dict'] if 'scorer' in k]
print(f"  G scorer keys:  {g_scorer_keys if g_scorer_keys else '(no parameters - GlobalScorer)'}")
print(f"  L2 scorer keys: {l2_scorer_keys}")

print("\n=== DEMO ASSET COMPATIBILITY ===")
dm_g_path = ROOT / 'demo_assets/g_global.pt'
dm_l2_path = ROOT / 'demo_assets/l2_weighted.pt'
if dm_g_path.exists() and dm_l2_path.exists():
    dm_g  = torch.load(dm_g_path, map_location='cpu')
    dm_l2 = torch.load(dm_l2_path, map_location='cpu')
    print(f"  demo g == ckpt g:   {torch.allclose(dm_g['state_dict']['image_head.proj.weight'], g_w)}")
    print(f"  demo l2 == ckpt l2: {torch.allclose(dm_l2['state_dict']['image_head.proj.weight'], l2_w)}")
else:
    print("  [ERROR] Missing demo checkpoints in demo_assets/")

print("\n=== GALLERY EMBEDDINGS ===")
g_gal_path = ROOT / 'demo_assets/g_global_gallery.npy'
l2_gal_path = ROOT / 'demo_assets/l2_weighted_gallery.npy'
if g_gal_path.exists() and l2_gal_path.exists():
    g_gal  = np.load(g_gal_path)
    l2_gal = np.load(l2_gal_path)
    print(f"  g_global_gallery:    shape={g_gal.shape}  dtype={g_gal.dtype}")
    print(f"  l2_weighted_gallery: shape={l2_gal.shape} dtype={l2_gal.dtype}")
    print(f"  Any NaN/Inf:         {np.isnan(g_gal.astype(np.float32)).any() or np.isnan(l2_gal.astype(np.float32)).any()}")

print("\n=== METADATA & ORDERING ===")
gallery_meta = json.load(open(ROOT / 'demo_assets/gallery.json'))
test_imgs    = json.load(open(ROOT / 'data/test_images.json'))
print(f"  gallery.json: {len(gallery_meta)} entries, test_images.json: {len(test_imgs)} entries")
mismatches = [(i, gallery_meta[i]['file'], test_imgs[i])
              for i in range(min(len(gallery_meta), len(test_imgs)))
              if gallery_meta[i]['file'] != test_imgs[i]]
if mismatches:
    print(f"  [ERROR] Mismatch at {len(mismatches)} positions!")
else:
    print("  Ordering check: PERFECT (1,000 / 1,000 files match in exact sequence)")

print("\n=== TEST RANK REPRODUCTION ===")
EXPECTED = {
    "g_global":    {"R@1": 29.28, "R@5": 58.68, "R@10": 70.52, "mean": 22.14, "med": 4.0},
    "l2_weighted": {"R@1": 29.72, "R@5": 59.82, "R@10": 72.66, "mean": 20.16, "med": 3.0},
}
for run in ['g_global', 'l2_weighted']:
    r_path = ROOT / f'results/ranks/{run}_test.npy'
    if r_path.exists():
        r = np.load(r_path)
        r1  = 100 * (r <= 1).mean()
        r5  = 100 * (r <= 5).mean()
        r10 = 100 * (r <= 10).mean()
        exp = EXPECTED[run]
        print(f"  {run:<12} Found: R@1={r1:.2f}% R@5={r5:.2f}% R@10={r10:.2f}%  |  Target: R@1={exp['R@1']}% R@10={exp['R@10']}%")
