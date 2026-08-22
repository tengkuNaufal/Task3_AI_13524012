import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data
from text_embed import embed, ART

train, test = load_data()
keys = sys.argv[1:] or ["minilm", "mpnet", "bge", "e5base"]
for k in keys:
    for split, df in [("train", train), ("test", test)]:
        f = ART / f"txt_{k}_{split}.npy"
        if f.exists():
            print("cached", f.name); continue
        t = time.time()
        a = embed(df["personality"].tolist(), k)
        np.save(f, a)
        print(k, split, a.shape, f"{time.time()-t:.1f}s", flush=True)
