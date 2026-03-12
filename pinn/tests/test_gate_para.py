import numpy as np
import torch
import matplotlib.pyplot as plt
from pinn.physics.gate import *
from pinn.default.default import *

def main():
    config = get_default_config(mode='para')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    # --- rectangle: [-W/2, W/2] x [0, H] ---
    W = float(config['para_width'])
    H = float(config['para_height'])
    zmax = float(config['para_zmax'])
    x_min, x_max = -W / 2.0, W / 2.0
    y_min, y_max = -H, H

    # gate params
    k_xy = float(config['k_r'])
    z0_frac = float(config['z0_frac'])
    alpha_z = float(config['alpha_z'])
    print(k_xy, z0_frac, alpha_z)
    # slices
    z_xy = 0.0        # XY slice height
    y_slice = 0.0     # XZ slice location (set to 0.0 if you want the ground edge line)

    # resolution
    nx, ny, nz = 241, 241, 241

    # =========================
    # 1) XY slice at z = z_xy
    # =========================
    xs = torch.linspace(x_min, x_max, nx, device=device, dtype=dtype)
    ys = torch.linspace(y_min, y_max, ny, device=device, dtype=dtype)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    Z = torch.full_like(X, float(z_xy))

    pts_xy = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], dim=1)
    # g_xy = (gate_rect_xy(pts_xy, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, k_xy=k_xy) *
    #         gate_z_ground(pts_xy, zmax=zmax, z0_frac=z0_frac, alpha_z=alpha_z)).reshape(ny, nx)
    
    r_max = float(np.sqrt((W * 0.5)**2 + (H)**2))
    r = torch.sqrt(pts_xy[:, 0]**2 + pts_xy[:, 1]**2)  # XY-radius

    g_xy = ((1.0 - r / r_max).clamp(min=0.0) *
            get_q_out(config) *
            gate_z_ground(pts_xy, zmax=zmax, z0_frac=z0_frac, alpha_z=alpha_z)
        ).reshape(ny, nx)
    
    plt.figure(figsize=(5.2, 4.2))
    im = plt.imshow(
        g_xy.detach().cpu().numpy(),
        origin="lower",
        extent=[x_min, x_max, y_min, y_max],
        aspect="auto",
    )
    plt.colorbar(im)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"g(x,y,z={z_xy:.3f})  (XY slice)")
    plt.tight_layout()
    plt.show()

    # =========================
    # 2) XZ slice at y = y_slice
    # =========================
    xs = torch.linspace(x_min, x_max, nx, device=device, dtype=dtype)
    zs = torch.linspace(0.0, zmax, nz, device=device, dtype=dtype)
    Z, X = torch.meshgrid(zs, xs, indexing="ij")   # shapes (nz, nx)
    Y = torch.full_like(X, float(y_slice))

    pts_xz = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], dim=1)
    g_xz = (gate_rect_xy(pts_xz, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, k_xy=k_xy) *
            gate_z_ground(pts_xz, zmax=zmax, z0_frac=z0_frac, alpha_z=alpha_z)).reshape(nz, nx)

    plt.figure(figsize=(5.2, 4.2))
    im = plt.imshow(
        g_xz.detach().cpu().numpy(),
        origin="lower",
        extent=[x_min, x_max, 0.0, zmax],
        aspect="auto",
    )
    plt.colorbar(im)
    plt.xlabel("x")
    plt.ylabel("z")
    plt.title(f"g(x,y={y_slice:.3f},z)  (XZ slice)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()