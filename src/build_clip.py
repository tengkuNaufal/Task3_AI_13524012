import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data
from image_features import clip_embed, cached

train, test = load_data()
for split, df in [("train", train), ("test", test)]:
    t = time.time()
    a = cached(f"img_clip_{split}", clip_embed, df["img_path"].tolist())
    print("clip", split, a.shape, f"{time.time()-t:.0f}s", flush=True)
