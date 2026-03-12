import numpy as np
import torch
import matplotlib.pyplot as plt
from pinn.physics.utils import speed_scale, get_rho_and_v, get_rho_from_v


def plot_plane_prob(
    model,
    config,
    *,
    n: int = 100,
    z0: float = 0.0,
    savepath: str | None = None,
    show: bool = True,
    device=None,
    rad=None,                 # RAD sampler object with .sample(n, seed=...)
    rad_vis_n: int = 40000,   # number of RAD points for visualization
    rad_seed: int = 0,
    rad_y_band: float | None = None,  # XZ slice thickness: |y| <= band
    rad_z_band: float | None = None,  # XY slice thickness: |z-z0| <= band
    rad_alpha: float = 0.06,
    rad_s: float = 2.0,
):
    """
    5 rows x 2 cols:
      Row 0: density (XZ, XY)
      Row 1: potential (XZ, XY)
      Row 2: velocity quiver (XZ, XY)
      Row 3: flow quiver (XZ, XY)
      Row 4: RAD point cloud slices (XZ, XY)
    """

    if device is None:
        device = next(model.parameters()).device

    r = float(config["r_outer"])
    r_inner = float(config["r_inner"])

    xs = np.linspace(-r, r, n)
    ys = np.linspace(-r, r, n)
    zs = np.linspace(0.0, r, n)

    # XZ plane (y=0)
    X_xz, Z_xz = np.meshgrid(xs, zs)
    Y_xz = np.zeros_like(X_xz)
    xyz_xz = np.stack([X_xz.ravel(), Y_xz.ravel(), Z_xz.ravel()], axis=1)

    # XY plane (z=z0)
    X_xy, Y_xy = np.meshgrid(xs, ys)
    Z_xy = np.full_like(X_xy, float(z0))
    xyz_xy = np.stack([X_xy.ravel(), Y_xy.ravel(), Z_xy.ravel()], axis=1)

    def pred(xyz_np):
        x = torch.tensor(xyz_np, dtype=torch.float32, device=device)
        if int(config["out_dim"]) == 1:
            x = x.requires_grad_(True)
            y = model(x)
            u = y.reshape(-1, 1)
            rho, v, _ = get_rho_and_v(model, config, x, u)
            out = torch.cat([u, rho, v], dim=1)  # (N,5)
            return out.detach().cpu().numpy()

        elif int(config["out_dim"]) == 2:
            x = x.requires_grad_(True)
            y = model(x)  # (N,2) = [u, rho]
            u = y[:, 0]
            rho = y[:, 1]

            du = torch.autograd.grad(
                outputs=u,
                inputs=x,
                grad_outputs=torch.ones_like(u),
                create_graph=False,
                retain_graph=False,
            )[0]  # (N,3)

            V = speed_scale(config, rho)
            grad_norm = torch.linalg.norm(du, dim=1, keepdim=True).clamp_min(1e-8)
            v = -V[:, None] * du / grad_norm  # (N,3)

            out = torch.cat([u[:, None], rho[:, None], v], dim=1)  # (N,5)
            return out.detach().cpu().numpy()
        
        elif int(config["out_dim"]) == 4:
            y = model(x)                 
            u = y[:, 0]
            v = y[:, 1:]
            rho = get_rho_from_v(model, config, v)
            out = torch.cat([u[:, None], rho, v], dim=1)  # (N,5)
            return out.detach().cpu().numpy()
        
        else:
            with torch.no_grad():
                y = model(x)  # (N,5)
                return y.detach().cpu().numpy()

    out_xz = pred(xyz_xz)
    out_xy = pred(xyz_xy)

    u_xz, rho_xz = out_xz[:, 0], out_xz[:, 1]
    vx_xz, vy_xz, vz_xz = out_xz[:, 2], out_xz[:, 3], out_xz[:, 4]
    qx_xz, qy_xz, qz_xz = rho_xz * vx_xz, rho_xz * vy_xz, rho_xz * vz_xz

    u_xy, rho_xy = out_xy[:, 0], out_xy[:, 1]
    vx_xy, vy_xy, vz_xy = out_xy[:, 2], out_xy[:, 3], out_xy[:, 4]
    qx_xy, qy_xy, qz_xy = rho_xy * vx_xy, rho_xy * vy_xy, rho_xy * vz_xy

    def dome_mask(xyz_np):
        x, y, z = xyz_np[:, 0], xyz_np[:, 1], xyz_np[:, 2]
        outside = (x * x + y * y + z * z) > (r * r)
        below = z < 0.0
        inner = (x * x + y * y + z * z) < (r_inner * r_inner)
        return outside | below | inner

    mask_xz = dome_mask(xyz_xz)
    mask_xy = dome_mask(xyz_xy)

    def mask_reshape(a_1d, mask_1d, shape):
        a = a_1d.copy()
        a[mask_1d] = np.nan
        return a.reshape(shape)

    rho_xz_g = mask_reshape(rho_xz, mask_xz, X_xz.shape)
    u_xz_g   = mask_reshape(u_xz,   mask_xz, X_xz.shape)
    vx_xz_g  = mask_reshape(vx_xz,  mask_xz, X_xz.shape)
    vz_xz_g  = mask_reshape(vz_xz,  mask_xz, X_xz.shape)
    qx_xz_g  = mask_reshape(qx_xz,  mask_xz, X_xz.shape)
    qz_xz_g  = mask_reshape(qz_xz,  mask_xz, X_xz.shape)

    rho_xy_g = mask_reshape(rho_xy, mask_xy, X_xy.shape)
    u_xy_g   = mask_reshape(u_xy,   mask_xy, X_xy.shape)
    vx_xy_g  = mask_reshape(vx_xy,  mask_xy, X_xy.shape)
    vy_xy_g  = mask_reshape(vy_xy,  mask_xy, X_xy.shape)
    qx_xy_g  = mask_reshape(qx_xy,  mask_xy, X_xy.shape)
    qy_xy_g  = mask_reshape(qy_xy,  mask_xy, X_xy.shape)

    # ---- RAD point cloud (new row) ----
    rad_pts = None
    if rad is not None and hasattr(rad, "sample"):
        pts = rad.sample(rad_vis_n, seed=rad_seed)
        if torch.is_tensor(pts):
            pts = pts.detach().cpu().numpy()
        else:
            pts = np.asarray(pts)
        if pts.ndim == 2 and pts.shape[1] == 3:
            rad_pts = pts

    if rad_y_band is None:
        rad_y_band = 0.03 * r
    if rad_z_band is None:
        rad_z_band = 0.03 * r

    def plot_rad_cloud_xz(ax):
        ax.set_title(f"RAD point cloud (XZ slice, |y|≤{rad_y_band:.3g})")
        ax.set_xlabel("x"); ax.set_ylabel("z")
        ax.set_xlim(-r, r); ax.set_ylim(-0.05, r)
        if rad_pts is None:
            ax.text(0.5, 0.5, "RAD not provided", transform=ax.transAxes,
                    ha="center", va="center")
            return
        m = np.abs(rad_pts[:, 1]) <= rad_y_band
        p = rad_pts[m]
        if p.shape[0] == 0:
            ax.text(0.5, 0.5, "No RAD points in slice", transform=ax.transAxes,
                    ha="center", va="center")
            return
        ax.scatter(p[:, 0], p[:, 2], s=rad_s, alpha=rad_alpha)

    def plot_rad_cloud_xy(ax):
        ax.set_title(f"RAD point cloud (XY slice, |z−{float(z0):.3g}|≤{rad_z_band:.3g})")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_xlim(-r, r); ax.set_ylim(-r, r)
        ax.set_aspect("equal", adjustable="box")
        if rad_pts is None:
            ax.text(0.5, 0.5, "RAD not provided", transform=ax.transAxes,
                    ha="center", va="center")
            return
        m = np.abs(rad_pts[:, 2] - float(z0)) <= rad_z_band
        p = rad_pts[m]
        if p.shape[0] == 0:
            ax.text(0.5, 0.5, "No RAD points in slice", transform=ax.transAxes,
                    ha="center", va="center")
            return
        ax.scatter(p[:, 0], p[:, 1], s=rad_s, alpha=rad_alpha)

    # ---- figure ----
    fig, axs = plt.subplots(5, 2, figsize=(9, 18))

    def nan_minmax(a):
        return np.nanmin(a), np.nanmax(a)

    rho_vmin, rho_vmax = nan_minmax(rho_xz_g)
    u_vmin, u_vmax = nan_minmax(u_xz_g)

    # Row 0: density
    im0 = axs[0, 0].imshow(rho_xz_g, origin="lower", extent=[-r, r, 0, r], aspect="auto",
                          vmin=rho_vmin, vmax=rho_vmax)
    axs[0, 0].set_title(r"Density $\rho$ (XZ)")
    axs[0, 0].set_xlabel("x"); axs[0, 0].set_ylabel("z")
    axs[0, 0].set_ylim(-0.05, r)
    fig.colorbar(im0, ax=axs[0, 0])

    im1 = axs[0, 1].imshow(rho_xy_g, origin="lower", extent=[-r, r, -r, r], aspect="equal",
                          vmin=rho_vmin, vmax=rho_vmax)
    axs[0, 1].set_title(r"Density $\rho$ (XY)")
    axs[0, 1].set_xlabel("x"); axs[0, 1].set_ylabel("y")
    fig.colorbar(im1, ax=axs[0, 1])

    # Row 1: potential
    im2 = axs[1, 0].imshow(u_xz_g, origin="lower", extent=[-r, r, 0, r], aspect="auto",
                          vmin=u_vmin, vmax=u_vmax)
    axs[1, 0].set_title("Potential u (XZ)")
    axs[1, 0].set_xlabel("x"); axs[1, 0].set_ylabel("z")
    axs[1, 0].set_ylim(-0.05, r)
    fig.colorbar(im2, ax=axs[1, 0])

    im3 = axs[1, 1].imshow(u_xy_g, origin="lower", extent=[-r, r, -r, r], aspect="equal",
                          vmin=u_vmin, vmax=u_vmax)
    axs[1, 1].set_title(f"Potential u (XY, z={z0})")
    axs[1, 1].set_xlabel("x"); axs[1, 1].set_ylabel("y")
    fig.colorbar(im3, ax=axs[1, 1])

    # Row 2: velocity
    step = max(n // 25, 1)
    axs[2, 0].quiver(X_xz[::step, ::step], Z_xz[::step, ::step],
                     vx_xz_g[::step, ::step], vz_xz_g[::step, ::step])
    axs[2, 0].set_title("Velocity v (XZ)")
    axs[2, 0].set_xlabel("x"); axs[2, 0].set_ylabel("z")
    axs[2, 0].set_xlim(-r, r); axs[2, 0].set_ylim(-0.05, r)

    axs[2, 1].quiver(X_xy[::step, ::step], Y_xy[::step, ::step],
                     vx_xy_g[::step, ::step], vy_xy_g[::step, ::step])
    axs[2, 1].set_title(f"Velocity v (XY, z={z0})")
    axs[2, 1].set_xlabel("x"); axs[2, 1].set_ylabel("y")
    axs[2, 1].set_xlim(-r, r); axs[2, 1].set_ylim(-r, r)

    # Row 3: flow
    axs[3, 0].quiver(X_xz[::step, ::step], Z_xz[::step, ::step],
                     qx_xz_g[::step, ::step], qz_xz_g[::step, ::step])
    axs[3, 0].set_title("Flow q (XZ)")
    axs[3, 0].set_xlabel("x"); axs[3, 0].set_ylabel("z")
    axs[3, 0].set_xlim(-r, r); axs[3, 0].set_ylim(-0.05, r)

    axs[3, 1].quiver(X_xy[::step, ::step], Y_xy[::step, ::step],
                     qx_xy_g[::step, ::step], qy_xy_g[::step, ::step])
    axs[3, 1].set_title(f"Flow q (XY, z={z0})")
    axs[3, 1].set_xlabel("x"); axs[3, 1].set_ylabel("y")
    axs[3, 1].set_xlim(-r, r); axs[3, 1].set_ylim(-r, r)

    # Row 4: RAD point cloud
    plot_rad_cloud_xz(axs[4, 0])
    plot_rad_cloud_xy(axs[4, 1])

    plt.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, dpi=250)

    if show:
        plt.show()

    plt.close(fig)
    return fig
