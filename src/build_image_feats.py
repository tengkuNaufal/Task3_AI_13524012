import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data
from image_features import cnn_embed, cached

train, test = load_data()
for arch in ["resnet50", "convnext_tiny"]:
    for split, df in [("train", train), ("test", test)]:
        t = time.time()
        a = cached(f"img_{arch}_{split}", cnn_embed, df["img_path"].tolist(), arch=arch)
        print(arch, split, a.shape, f"{time.time()-t:.1f}s", flush=True)
