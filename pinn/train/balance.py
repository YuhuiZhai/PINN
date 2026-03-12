import torch

def _grad_norm(loss, params, *, retain_graph: bool):
    grads = torch.autograd.grad(
        loss, params,
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True,
    )
    s = 0.0
    for g in grads:
        if g is not None:
            s = s + (g.detach()**2).sum()
    return torch.sqrt(s + 1e-30)

def balance_by_grad_norm(
    losses: dict[str, torch.Tensor],
    params,
    *,
    base_weights: dict[str, float] | None = None,
    power: float = 1.0,
    ema: float = 0.0,
    prev: dict[str, float] | None = None,
    eps: float = 1e-12,
):
    base_weights = base_weights or {}

    keys = [k for k,v in losses.items() if torch.is_tensor(v) and v.requires_grad]
    g = {}

    if not keys:
        w = {k: float(base_weights.get(k, 1.0)) for k in losses.keys()}
        return w, g

    active = []
    for i, k in enumerate(keys):
        retain = (i != len(keys) - 1)   # keep graph until last grad_norm
        gk = _grad_norm(losses[k], params, retain_graph=retain).item()
        g[k] = gk
        if gk > 0:
            active.append(gk)

    if not active:
        w = {k: float(base_weights.get(k, 1.0)) for k in losses.keys()}
        return w, g

    target = sum(active) / len(active)

    w = {}
    for k in losses.keys():
        gk = g.get(k, 0.0)
        wk = (target / (gk + eps)) ** power if gk > 0 else 0.0
        wk *= float(base_weights.get(k, 1.0))
        if prev is not None and ema > 0.0 and k in prev:
            wk = ema * float(prev[k]) + (1.0 - ema) * wk
        w[k] = float(wk)

    return w, g
