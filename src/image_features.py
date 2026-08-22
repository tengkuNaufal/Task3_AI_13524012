"""Image embedding extraction (CNN backbones + CLIP), cached to artifacts/."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT

ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)


def load_rgb(path, bg=(255, 255, 255)):
    """Decode a webp/png and flatten transparency onto a white canvas."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        canvas = Image.new("RGB", im.size, bg)
        canvas.paste(im, mask=im.split()[-1])
        im = canvas
    return im.convert("RGB")


@torch.no_grad()
def cnn_embed(paths, arch="resnet50", batch=32):
    """Global-pooled features from an ImageNet-pretrained CNN (no attention anywhere)."""
    import torchvision.models as tvm
    from torchvision import transforms

    builders = {
        "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2),
        "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1),
        "convnext_tiny": (tvm.convnext_tiny, tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
        "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1),
    }
    fn, w = builders[arch]
    model = fn(weights=w).eval()
    model.classifier = torch.nn.Identity() if hasattr(model, "classifier") else model
    if hasattr(model, "fc"):
        model.fc = torch.nn.Identity()
    tf = w.transforms()

    out = []
    for i in range(0, len(paths), batch):
        ims = [tf(load_rgb(p)) for p in paths[i:i + batch]]
        z = model(torch.stack(ims))
        out.append(torch.flatten(z, 1).numpy())
    return np.concatenate(out)


@torch.no_grad()
def clip_embed(paths, model_id="openai/clip-vit-base-patch32", batch=32):
    """CLIP ViT image embeddings (transformer, discriminative - not a generative VLM)."""
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(model_id).eval()
    proc = CLIPProcessor.from_pretrained(model_id)
    out = []
    for i in range(0, len(paths), batch):
        ims = [load_rgb(p) for p in paths[i:i + batch]]
        inp = proc(images=ims, return_tensors="pt")
        z = model.get_image_features(**inp)
        # transformers>=5 returns a ModelOutput here instead of a bare tensor
        if not isinstance(z, torch.Tensor):
            z = getattr(z, "image_embeds", None)
            if z is None:
                z = model.visual_projection(model.vision_model(**inp).pooler_output)
        out.append(torch.nn.functional.normalize(z, dim=-1).numpy())
    return np.concatenate(out)


def cached(name, fn, *args, **kw):
    f = ART / f"{name}.npy"
    if f.exists():
        return np.load(f)
    arr = fn(*args, **kw)
    np.save(f, arr)
    return arr
