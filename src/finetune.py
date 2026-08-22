"""Fine-tune a pretrained encoder end-to-end on the same 5-fold split used by every
other pipeline, so the OOF probabilities stay directly comparable and stackable.

CPU-only box, so the loop uses dynamic per-batch padding (mean length 216 vs a 288
cap) which cuts roughly a quarter of the wall time at identical results.
"""
import argparse, sys, time, random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_data, folds, ROOT, SEED
from cv import score

ART = ROOT / "artifacts"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


class TextDS(Dataset):
    def __init__(self, ids, y=None):
        self.ids, self.y = ids, y

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return (self.ids[i], -1 if self.y is None else int(self.y[i]))


def make_collate(pad_id):
    def collate(batch):
        seqs, ys = zip(*batch)
        n = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
        out = {"input_ids": ids, "attention_mask": att}
        if ys[0] >= 0:
            out["labels"] = torch.tensor(ys)
        return out
    return collate


def run(model_id, tag, epochs=4, lr=3e-5, bs=16, max_len=288, seed=SEED):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    train, test = load_data()
    y = train["y"].values
    fid = folds(y)
    tok = AutoTokenizer.from_pretrained(model_id)
    enc = lambda texts: tok(list(texts), truncation=True, max_length=max_len)["input_ids"]
    ids_tr, ids_te = enc(train["personality"]), enc(test["personality"])
    collate = make_collate(tok.pad_token_id)
    test_loader = DataLoader(TextDS(ids_te), batch_size=32, collate_fn=collate)

    oof = np.zeros((len(y), 3))
    test_p = np.zeros((len(test), 3))
    n_folds = fid.max() + 1
    ckpt = ART / "folds"
    ckpt.mkdir(exist_ok=True)

    for k in range(n_folds):
        # Each fold is checkpointed as soon as it finishes: a 5-fold CPU run takes well
        # over an hour, and an interruption should cost one fold, not the whole run.
        fo, ft_ = ckpt / f"{tag}_oof_f{k}.npy", ckpt / f"{tag}_test_f{k}.npy"
        if fo.exists() and ft_.exists():
            oof[fid == k] = np.load(fo)
            test_p += np.load(ft_) / n_folds
            print(f"  [{tag}] fold{k} restored from checkpoint "
                  f"{score(y[fid == k], oof[fid == k])}", flush=True)
            continue
        set_seed(seed + k)
        tr_idx, va_idx = np.where(fid != k)[0], np.where(fid == k)[0]
        model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=3)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        dtr = DataLoader(TextDS([ids_tr[i] for i in tr_idx], y[tr_idx]),
                         batch_size=bs, shuffle=True, collate_fn=collate)
        dva = DataLoader(TextDS([ids_tr[i] for i in va_idx]), batch_size=32, collate_fn=collate)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=len(dtr) * epochs, pct_start=0.1,
            anneal_strategy="linear")

        t0 = time.time()
        for ep in range(epochs):
            model.train()
            tot = 0.0
            for batch in dtr:
                opt.zero_grad()
                out = model(**batch)
                out.loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
                tot += out.loss.item()
            print(f"  [{tag}] fold{k} ep{ep} loss={tot/len(dtr):.4f} {time.time()-t0:.0f}s", flush=True)

        model.eval()
        with torch.no_grad():
            pv = np.concatenate([torch.softmax(model(**b).logits, -1).numpy() for b in dva])
            pt = np.concatenate([torch.softmax(model(**b).logits, -1).numpy()
                                 for b in test_loader])
        oof[va_idx] = pv
        test_p += pt / n_folds
        np.save(fo, pv); np.save(ft_, pt)
        print(f"  [{tag}] fold{k} {score(y[va_idx], oof[va_idx])}", flush=True)

    np.save(ART / f"oof_{tag}.npy", oof)
    np.save(ART / f"test_{tag}.npy", test_p)
    print(f"[{tag}] OVERALL {score(y, oof)}", flush=True)
    return oof, test_p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=288)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    run(a.model, a.tag, a.epochs, a.lr, a.bs, a.max_len, a.seed)
