"""Test-time adaptation to an unseen scanner (no labels needed).

* AdaBN (Li et al., 2016): re-estimate BatchNorm statistics on target images.
* TENT (Wang et al., ICLR 2021): update only BatchNorm affine parameters by
  minimising prediction entropy on the incoming target batches.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def adabn(model, x_target, batch_size=128):
    model = copy.deepcopy(model)
    model.set_mixstyle(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None          # cumulative moving average
    model.train()
    for i in range(0, len(x_target), batch_size):
        model(x_target[i:i + batch_size])
    model.eval()
    return model


def tent(model, x_target, batch_size=64, steps=1, lr=5e-4, seed=0):
    """Online TENT over the target stream. Returns (adapted model, probabilities)."""
    model = copy.deepcopy(model)
    model.set_mixstyle(False)
    model.train()
    model.dropout.eval()
    params = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.track_running_stats = False
            m.running_mean, m.running_var = None, None
            params += [m.weight, m.bias]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(x_target), generator=g)
    probs = torch.zeros(len(x_target), model.classifier.out_features)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        xb = x_target[idx]
        for _ in range(steps):
            logits, _, _ = model(xb)
            p = logits.softmax(1)
            ent = -(p * logits.log_softmax(1)).sum(1).mean()
            # diversity term keeps predictions from collapsing to a single class
            pm = p.mean(0)
            div = (pm * pm.clamp_min(1e-8).log()).sum()
            loss = ent + div
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            probs[idx] = model(xb)[0].softmax(1)
    return model, probs


@torch.no_grad()
def predict(model, x, batch_size=256):
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        out.append(F.softmax(model(x[i:i + batch_size])[0], 1))
    return torch.cat(out)
