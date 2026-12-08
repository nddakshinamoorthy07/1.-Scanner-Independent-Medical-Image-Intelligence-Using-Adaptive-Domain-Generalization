"""CNN with feature-level domain generalisation.

* MixStyle (Zhou et al., ICLR 2021): mixes channel-wise feature statistics
  (mean/std ~ "style" ~ scanner appearance) between samples in the shallow
  layers, so the network cannot rely on scanner style.
* Domain-adversarial head with gradient reversal (DANN, Ganin et al., JMLR 2016):
  a scanner classifier is trained on the features while the gradient reversal
  pushes the encoder to make features that do NOT reveal the scanner.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MixStyle(nn.Module):
    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__()
        self.p, self.eps = p, eps
        self.beta = torch.distributions.Beta(alpha, alpha)
        self.enabled = True

    def forward(self, x):
        if not self.training or not self.enabled or torch.rand(1).item() > self.p:
            return x
        B = x.size(0)
        mu = x.mean((2, 3), keepdim=True)
        sig = (x.var((2, 3), keepdim=True) + self.eps).sqrt()
        mu, sig = mu.detach(), sig.detach()
        xn = (x - mu) / sig
        lam = self.beta.sample((B, 1, 1, 1)).to(x.device)
        perm = torch.randperm(B)
        mu2 = lam * mu + (1 - lam) * mu[perm]
        sig2 = lam * sig + (1 - lam) * sig[perm]
        return xn * sig2 + mu2


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x, lam):
    return _GradReverse.apply(x, lam)


def conv_block(cin, cout, double=True):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if double:
        layers += [nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, nn.MaxPool2d(2))


class DGNet(nn.Module):
    def __init__(self, n_classes=2, n_domains=3, mixstyle=False, widths=(16, 32, 64, 128)):
        super().__init__()
        w = widths
        self.block1 = conv_block(1, w[0], double=False)
        self.block2 = conv_block(w[0], w[1], double=False)
        self.block3 = conv_block(w[1], w[2])
        self.block4 = conv_block(w[2], w[3])
        self.ms1 = MixStyle() if mixstyle else nn.Identity()
        self.ms2 = MixStyle() if mixstyle else nn.Identity()
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(w[3], n_classes)
        self.domain_head = nn.Sequential(nn.Linear(w[3], 128), nn.ReLU(inplace=True),
                                         nn.Linear(128, n_domains))
        self.feat_dim = w[3]

    def features(self, x, return_map=False):
        x = self.ms1(self.block1(x))
        x = self.ms2(self.block2(x))
        x = self.block3(x)
        fmap = self.block4(x)
        f = F.adaptive_avg_pool2d(fmap, 1).flatten(1)
        return (f, fmap) if return_map else f

    def forward(self, x, grl_lambda=0.0):
        f = self.features(x)
        logits = self.classifier(self.dropout(f))
        dom = self.domain_head(grad_reverse(f, grl_lambda)) if grl_lambda > 0 else None
        return logits, dom, f

    def set_mixstyle(self, on):
        for m in (self.ms1, self.ms2):
            if isinstance(m, MixStyle):
                m.enabled = on
