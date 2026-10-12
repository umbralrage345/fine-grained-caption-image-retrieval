# Demo packaging

After real G/L2 training, build the CPU demo package:

```bash
python scripts/make_demo_assets.py --runs g_global l2_weighted \
  --data_dir data --feat_dir features \
  --images_dir /path/to/flickr30k_images --out_dir demo_assets
```

Then test all required queries:

```bash
python app.py --cli "a man riding a bicycle"
python app.py --cli "two people standing next to a car"
python app.py --cli "a dog running through the grass"
```

Finally launch:

```bash
python app.py
```
