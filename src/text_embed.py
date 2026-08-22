"""Frozen sentence-embedding extraction from pretrained transformer encoders."""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT

ART = ROOT / "artifacts"; ART.mkdir(exist_ok=True)

# prefix + pooling convention differs per model family
SPECS = {
    "e5base":  ("intfloat/e5-base-v2", "query: ", "mean"),
    "e5large": ("intfloat/e5-large-v2", "query: ", "mean"),
    "bge":     ("BAAI/bge-base-en-v1.5", "", "cls"),
    "mpnet":   ("sentence-transformers/all-mpnet-base-v2", "", "mean"),
    "minilm":  ("sentence-transformers/all-MiniLM-L6-v2", "", "mean"),
}


@torch.no_grad()
def embed(texts, key, batch=16, max_len=512):
    from transformers import AutoModel, AutoTokenizer
    model_id, prefix, pool = SPECS[key]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).eval()
    out = []
    for i in range(0, len(texts), batch):
        chunk = [prefix + t for t in texts[i:i + batch]]
        enc = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        h = model(**enc).last_hidden_state
        if pool == "cls":
            z = h[:, 0]
        else:
            m = enc["attention_mask"].unsqueeze(-1).float()
            z = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(z, dim=-1).numpy())
    return np.concatenate(out)
