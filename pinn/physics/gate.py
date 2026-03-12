import torch

def gate_rect_xy(
    x: torch.Tensor,  # (N,3)
    *,
    x_min: float, x_max: float,
    y_min: float, y_max: float,
    k_xy: float = 15.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Dome-style boundary gate for an axis-aligned rectangle.
    0 on boundary, ~1 inside, with tunable boundary-layer thickness via k_xy.
    """
    X = x[:, 0]
    Y = x[:, 1]

    device, dtype = x.device, x.dtype
    x_min = torch.as_tensor(x_min, device=device, dtype=dtype)
    x_max = torch.as_tensor(x_max, device=device, dtype=dtype)
    y_min = torch.as_tensor(y_min, device=device, dtype=dtype)
    y_max = torch.as_tensor(y_max, device=device, dtype=dtype)

    xc = 0.5 * (x_min + x_max)
    yc = 0.5 * (y_min + y_max)
    a  = 0.5 * (x_max - x_min)  # half-width
    b  = 0.5 * (y_max - y_min)  # half-height

    # "rectangle radius" s = 1 on boundary
    sx = (X - xc).abs() / (a + eps)
    sy = (Y - yc).abs() / (b + eps)
    s  = torch.maximum(sx, sy)

    # depth-to-boundary in [0,1] (inside), 0 outside too
    d = (1.0 - s).clamp_min(0.0)

    k = torch.as_tensor(k_xy, device=device, dtype=dtype)
    denom = (1.0 - torch.exp(-k)).clamp_min(eps)
    gxy = (1.0 - torch.exp(-k * d)) / denom
    return gxy


def gate_z_ground(
    x: torch.Tensor,  # (N,3)
    *,
    zmax: float,
    z0_frac: float = 0.1,
    alpha_z: float = 10.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    z = x[:, 2].clamp_min(0.0)
    device, dtype = x.device, x.dtype
    zmax_t = torch.as_tensor(zmax, device=device, dtype=dtype).clamp_min(eps)
    z0 = torch.as_tensor(z0_frac, device=device, dtype=dtype) * zmax_t
    a  = torch.as_tensor(alpha_z, device=device, dtype=dtype)
    gxz = torch.sigmoid(a * (z0 - z) / (zmax_t + eps))
    return gxz
