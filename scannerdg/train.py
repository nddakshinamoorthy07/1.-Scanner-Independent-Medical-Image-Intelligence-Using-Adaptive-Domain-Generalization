"""Leave-one-scanner-out training and evaluation."""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .adapt import adabn, predict, tent
from .augment import adaptive_augment
from .model import DGNet
from .preprocessing import NyulStandardizer, raw_normalize

METHODS = {
    "erm":     dict(label="Baseline CNN (ERM)", harmonize=False, augment=False, mixstyle=False, dann=False),
    "dip":     dict(label="+ DIP harmonisation", harmonize=True, augment=False, mixstyle=False, dann=False),
    "dip_aug": dict(label="+ scanner augmentation", harmonize=True, augment=True, mixstyle=False, dann=False),
    "adg":     dict(label="+ MixStyle + DANN", harmonize=True, augment=True, mixstyle=True, dann=True),
}
# "adg_tta" (= adg model + AdaBN + TENT at test time) is evaluated from the adg run.
ALL_RESULTS = ["erm", "dip", "dip_aug", "adg", "adg_tta"]
RESULT_LABELS = {**{k: v["label"] for k, v in METHODS.items()},
                 "adg_tta": "+ test-time adaptation (full ADG)"}


def metrics(y, prob):
    pred = prob.argmax(1)
    out = dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred, average="macro"))
    try:
        out["auc"] = roc_auc_score(y, prob[:, 1]) if prob.shape[1] == 2 else \
            roc_auc_score(y, prob, multi_class="ovr")
    except ValueError:
        out["auc"] = float("nan")
    return out


def prepare_inputs(data, src_train_idx, harmonize):
    """Return float array [N,H,W] and the standardiser (or None)."""
    if not harmonize:
        return np.stack([raw_normalize(im) for im in data["images"]]), None
    std = NyulStandardizer().fit(data["cleaned"][src_train_idx], data["fg"][src_train_idx])
    x = np.stack([std.transform(c, m) for c, m in zip(data["cleaned"], data["fg"])])
    return x, std


def run_fold(data, target, method, epochs=15, seed=0, batch_size=64, lr=2e-3,
             out_dir=None, verbose=True):
    cfg = METHODS[method]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    dom, y = data["domains"], data["labels"]
    n_classes = len(data["class_names"])
    src_idx = np.where(dom != target)[0]
    tgt_idx = np.where(dom == target)[0]
    perm = rng.permutation(src_idx)
    n_val = int(0.15 * len(perm))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    x_all, std = prepare_inputs(data, tr_idx, cfg["harmonize"])
    X = torch.from_numpy(x_all).float().unsqueeze(1)
    M = torch.from_numpy(data["fg"]).float().unsqueeze(1)
    Y = torch.from_numpy(y).long()
    src_domains = sorted(set(dom[src_idx].tolist()))
    dmap = {d: i for i, d in enumerate(src_domains)}
    D = torch.tensor([dmap.get(int(d), -1) for d in dom])

    model = DGNet(n_classes, len(src_domains), mixstyle=cfg["mixstyle"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(tr_idx) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps_per_epoch)
    tr_t = torch.from_numpy(tr_idx)

    step, total = 0, epochs * steps_per_epoch
    for ep in range(epochs):
        model.train()
        order = tr_t[torch.randperm(len(tr_t))]
        tot_loss = 0.0
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            xb, yb, db, mb = X[idx], Y[idx], D[idx], M[idx]
            flip = torch.rand(len(idx)) < 0.5
            xb, mb = xb.clone(), mb.clone()
            xb[flip], mb[flip] = xb[flip].flip(-1), mb[flip].flip(-1)
            if cfg["augment"]:
                xb = adaptive_augment(xb, db, mb)
            p = step / total
            lam = 0.3 * (2 / (1 + np.exp(-10 * p)) - 1) if cfg["dann"] else 0.0
            logits, dlogits, _ = model(xb, grl_lambda=lam)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            if dlogits is not None:
                loss = loss + F.cross_entropy(dlogits, db)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            tot_loss += loss.item() * len(idx)
        if verbose:
            print(f"    epoch {ep + 1:2d}/{epochs} loss {tot_loss / len(tr_idx):.4f}"
                  f"  [{time.strftime('%H:%M:%S')}]", flush=True)

    model.eval()
    res = {"method": method, "target": str(data["domain_names"][target]), "seed": seed}
    val_m = metrics(y[val_idx], predict(model, X[val_idx]).numpy())
    tgt_m = metrics(y[tgt_idx], predict(model, X[tgt_idx]).numpy())
    res.update({f"val_{k}": v for k, v in val_m.items()})
    res.update({f"test_{k}": v for k, v in tgt_m.items()})
    results = [res]

    if method == "adg":
        ada = adabn(model, X[tgt_idx])
        _, prob = tent(ada, X[tgt_idx], seed=seed)
        r2 = dict(res, method="adg_tta")
        r2.update({f"test_{k}": v for k, v in metrics(y[tgt_idx], prob.numpy()).items()})
        results.append(r2)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state_dict=model.state_dict(), method=method, cfg=cfg,
                        n_domains=len(src_domains), n_classes=n_classes,
                        standard=None if std is None else std.standard.tolist(),
                        class_names=[str(c) for c in data["class_names"]],
                        source_domains=[str(data["domain_names"][d]) for d in src_domains],
                        target=str(data["domain_names"][target]), size=int(X.shape[-1])),
                   out_dir / f"{method}_target{data['domain_names'][target]}_seed{seed}.pt")
    if verbose:
        for r in results:
            print(f"  [{r['method']:8s}] target {r['target']}: "
                  f"source-val acc {r['val_acc']:.3f} | UNSEEN-scanner acc {r['test_acc']:.3f} "
                  f"auc {r['test_auc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return results, model


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = DGNet(ck["n_classes"], ck["n_domains"], mixstyle=ck["cfg"]["mixstyle"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    std = NyulStandardizer(ck["standard"]) if ck["standard"] is not None else None
    return model, std, ck
