"""Explainability helpers: lexical weights, sentence occlusion, Grad-CAM, CLIP probes."""
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import LABELS


def top_lexical_features(vectorizer, clf, k=20):
    """Signed weights of a linear text model -> the words each class is built on."""
    names = np.array(vectorizer.get_feature_names_out())
    coef = clf.coef_
    out = {}
    for i, lab in enumerate(LABELS):
        order = np.argsort(coef[i])
        out[lab] = {
            "pro": [(names[j], float(coef[i][j])) for j in order[::-1][:k]],
            "anti": [(names[j], float(coef[i][j])) for j in order[:k]],
        }
    return out


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", str(text).strip())
    return [p for p in parts if p.strip()]


def sentence_occlusion(predict_fn, text, target=None):
    """Leave-one-sentence-out: how much does each sentence move the class score?

    Model-agnostic, so the same routine explains the fine-tuned encoder and the
    TF-IDF model, and it stays faithful to the model actually shipped.
    """
    sents = split_sentences(text)
    base = predict_fn([text])[0]
    t = int(np.argmax(base)) if target is None else target
    contrib = []
    for i in range(len(sents)):
        ablated = " ".join(sents[:i] + sents[i + 1:])
        if not ablated.strip():
            contrib.append(0.0); continue
        p = predict_fn([ablated])[0]
        contrib.append(float(base[t] - p[t]))
    return sents, np.array(contrib), base, t


def gradcam(model, tensor, target_layer, class_idx=None):
    """Grad-CAM for a torchvision CNN. Returns a HxW map in [0, 1]."""
    feats, grads = {}, {}
    h1 = target_layer.register_forward_hook(lambda m, i, o: feats.__setitem__("v", o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
    model.zero_grad()
    logits = model(tensor)
    idx = logits.argmax(1) if class_idx is None else torch.tensor([class_idx])
    logits[0, idx].backward()
    h1.remove(); h2.remove()
    w = grads["v"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats["v"]).sum(1))[0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).detach().numpy()


@torch.no_grad()
def clip_prompt_probe(image_paths, prompts, model_id="openai/clip-vit-base-patch32"):
    """Cosine similarity between images and hand-written descriptive prompts.

    A read-out of what CLIP's *visual* space encodes about these portraits - it is
    a similarity probe, not a generative caption.
    """
    from transformers import CLIPModel, CLIPProcessor
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from image_features import load_rgb

    model = CLIPModel.from_pretrained(model_id).eval()
    proc = CLIPProcessor.from_pretrained(model_id)
    ims = [load_rgb(p) for p in image_paths]
    inp = proc(text=prompts, images=ims, padding=True, return_tensors="pt")
    out = model(**inp)
    return out.logits_per_image.softmax(-1).numpy()
