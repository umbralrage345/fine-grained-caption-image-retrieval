# Backup demo recording script

Use this as the 2–3 minute fallback recording for the capstone/ML demo.

1. Start the app with `python app.py`.
2. Say: “This is our fine-grained caption-image retrieval system. We compare a global baseline, G, with our main local model, L2.”
3. Enter **a man riding a bicycle** and show G top-5.
4. Show L2 top-5 and point out the scores.
5. Click **Show L2 heatmap** and explain that the model learns which image regions are most relevant to important words.
6. Repeat quickly with **two people standing next to a car**.
7. Repeat with **a dog running through the grass**.
8. Finish: “Our hypothesis is that explicit word-to-region matching is especially useful for long, multi-object and spatial queries. We report the real Flickr30k metrics separately and do not treat synthetic smoke tests as experimental results.”

Record only after `python app.py --cli "a man riding a bicycle"` and the Gradio UI have been tested with the real demo assets.
