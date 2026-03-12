import torch
import torch.nn.functional as F

# ---- import your stuff ----
from pinn.models.nn import PINN
from pinn.physics.utils import transform
from pinn.geometry.half_dome_boundary import CustomerBoundarySampler, DepotBoundarySampler
from pinn.geometry.half_dome_interior import HalfDomeInteriorSampler
import yaml


def quick_test(config):
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    net = PINN(
        in_dim=3, out_dim=1,
        width=128, depth=4,
        activation="tanh",
        fourier_dim=64, fourier_sigma=1.0,
        output_transform=transform(config),
        device=device,
    )

    # 1) sample points
    # assume sampler returns Sample with .x as numpy or torch
    s = HalfDomeInteriorSampler(config)
    S = s.sample(2048, seed=0)   # adjust to your API
    x = S.x
    
    if not torch.is_tensor(x):
        x = torch.tensor(x, dtype=torch.float32)
    x = x.to(device).requires_grad_(True)

    # 2) forward
    y = net(x)  # (N,5) -> [u, rho, vx, vy, vz]
    assert y.shape == (x.shape[0], 5), f"Bad output shape: {y.shape}"
    u, rho, v = y[:, 0], y[:, 1], y[:, 2:5]

    # 3) basic sanity
    print("y stats:",
          "u[min,max]=", (u.min().item(), u.max().item()),
          "rho[min,max]=", (rho.min().item(), rho.max().item()),
          "||v||[min,max]=", (v.norm(dim=1).min().item(), v.norm(dim=1).max().item()))

    # 4) hard-BC checks on synthetic points (not relying on sampler)
    r_outer = float(config["r_outer"])

    x0 = torch.zeros(1, 3, device=device, requires_grad=True)
    y0 = net(x0)
    print("at origin:", y0.detach().cpu().numpy())

    # If you enforce u(0)=0 by multiplying by r, this should be exact (up to float eps)
    assert torch.allclose(y0[:, 0], torch.zeros_like(y0[:, 0]), atol=1e-6), "u(0) not ~0"

    # outer boundary point (on x-axis)
    xb = torch.tensor([[r_outer, 0.0, 0.0]], device=device, requires_grad=True)
    yb = net(xb)
    print("at r_outer:", yb.detach().cpu().numpy())

    # If you enforce rho(r_outer)=0 with a hard gate, this should be exact-ish
    # (If you used an approximate exp(-k r/r_outer), this WILL NOT be ~0 exactly.)
    assert torch.allclose(yb[:, 1], torch.zeros_like(yb[:, 1]), atol=1e-6), "rho(r_outer) not ~0"

    # 5) autograd check (can we differentiate?)
    loss = (u.mean() + rho.mean() + (v**2).mean())
    grads = torch.autograd.grad(loss, x, create_graph=False, retain_graph=False)[0]
    assert grads is not None and torch.isfinite(grads).all(), "Bad gradients"
    print("grad ok:", grads.abs().mean().item())

    print("✅ forward/BC/grad tests passed")


# -------------------
# Example usage
# -------------------
if __name__ == "__main__":
    with open("./pinn/configs/default.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    
    quick_test(cfg)    
