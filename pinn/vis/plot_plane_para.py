import numpy as np
import torch
import matplotlib.pyplot as plt

from pinn.physics.utils import speed_scale, get_rho_and_v, get_rho_from_v


def plot_plane_para(
    model,
    config,
    *,
    n: int = 150,
    z0: float = 0.0,               # XY slice height
    y_slice: float | None = None,  # XZ slice location (fixed y). default y=origin_y
    x_slice: float | None = None,  # YZ slice location (fixed x). default x=cx
    savepath: str | None = None,
    show: bool = True,
    device=None,
    sample_pts=None,               # (M,3) torch/np: points to overlay on conservation plots
):
    if device is None:
        device = next(model.parameters()).device

    # ---- geometry params (axis-aligned prism) ----
    W = float(config.get("para_width", config.get("width")))
    H = float(config.get("para_height", config.get("height")))
    zmax = float(config.get("para_zmax", config.get("zmax", H)))
    r_inner = float(config.get("r_inner", 0.0))

    # origin (cx, cy) is bottom rectangle reference
    cx = float(
        config.get(
            "origin_x",
            config.get("para_origin_xy", (0.0, 0.0))[0]
            if isinstance(config.get("para_origin_xy", (0.0, 0.0)), (tuple, list))
            else 0.0,
        )
    )
    cy = float(
        config.get(
            "origin_y",
            config.get("para_origin_xy", (0.0, 0.0))[1]
            if isinstance(config.get("para_origin_xy", (0.0, 0.0)), (tuple, list))
            else 0.0,
        )
    )

    # ---- symmetric x-domain: [cx - W/2, cx + W/2] ----
    x_min = cx - 0.5 * W
    x_max = cx + 0.5 * W
    y_min = cy
    y_max = cy + H

    # ---- choose XZ slice y ----
    if y_slice is None:
        y_slice = cy
    y_slice = float(np.clip(float(y_slice), y_min, y_max))

    # ---- choose YZ slice x ----
    if x_slice is None:
        x_slice = cx
    x_slice = float(np.clip(float(x_slice), x_min, x_max))

    # ---- XZ grid at y=y_slice ----
    xs_xz = np.linspace(x_min, x_max, n)
    zs_xz = np.linspace(0.0, zmax, n)
    X_xz, Z_xz = np.meshgrid(xs_xz, zs_xz)
    Y_xz = np.full_like(X_xz, y_slice)
    xyz_xz = np.stack([X_xz.ravel(), Y_xz.ravel(), Z_xz.ravel()], axis=1)

    # ---- XY grid at z=z0 ----
    xs_xy = np.linspace(x_min, x_max, n)
    ys_xy = np.linspace(y_min, y_max, n)
    X_xy, Y_xy = np.meshgrid(xs_xy, ys_xy)
    Z_xy = np.full_like(X_xy, float(z0))
    xyz_xy = np.stack([X_xy.ravel(), Y_xy.ravel(), Z_xy.ravel()], axis=1)

    # ---- YZ grid at x=x_slice ----
    ys_yz = np.linspace(y_min, y_max, n)
    zs_yz = np.linspace(0.0, zmax, n)
    Y_yz, Z_yz = np.meshgrid(ys_yz, zs_yz)
    X_yz = np.full_like(Y_yz, x_slice)
    xyz_yz = np.stack([X_yz.ravel(), Y_yz.ravel(), Z_yz.ravel()], axis=1)

    # ------------------------------
    # Prediction helpers
    # ------------------------------
    def pred(xyz_np: np.ndarray) -> np.ndarray:
        x = torch.tensor(xyz_np, dtype=torch.float32, device=device)
        out_dim = int(config["out_dim"])

        if out_dim == 1:
            x = x.requires_grad_(True)
            y = model(x)
            u = y.reshape(-1, 1)
            rho, v, V = get_rho_and_v(model, config, x, u)
            out = torch.cat([u, rho, v], dim=1)  # (N,5)
            return out.detach().cpu().numpy()

        elif out_dim == 2:
            x = x.requires_grad_(True)
            y = model(x)  # (N,2)=[u,rho]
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
            v = -V[:, None] * du / grad_norm
            out = torch.cat([u[:, None], rho[:, None], v], dim=1)  # (N,5)
            return out.detach().cpu().numpy()

        elif out_dim == 4:
            y = model(x)
            u = y[:, 0]
            v = y[:, 1:]
            rho = get_rho_from_v(model, config, v)  # (N,1)
            out = torch.cat([u[:, None], rho, v], dim=1)  # (N,5)
            return out.detach().cpu().numpy()

        else:
            with torch.no_grad():
                y = model(x)  # (N,5)
                return y.detach().cpu().numpy()

    def pred_cons(xyz_np: np.ndarray) -> np.ndarray:
        with torch.enable_grad():
            x = torch.tensor(xyz_np, dtype=torch.float32, device=device).requires_grad_(True)
            y = model(x)
            out_dim = int(config["out_dim"])

            if out_dim == 1:
                u = y[:, 0]
                rho, v, V = get_rho_and_v(model, config, x, u)
                rho = rho[:, 0]

            elif out_dim == 2:
                u = y[:, 0]
                rho = y[:, 1]
                du = torch.autograd.grad(
                    outputs=u,
                    inputs=x,
                    grad_outputs=torch.ones_like(u),
                    create_graph=True,
                    retain_graph=True,
                )[0]
                V = speed_scale(config, rho)
                grad_norm = torch.linalg.norm(du, dim=1, keepdim=True).clamp_min(1e-8)
                v = -V[:, None] * du / grad_norm

            elif out_dim == 4:
                v = y[:, 1:]
                rho = get_rho_from_v(model, config, v)[:, 0]

            else:  # out_dim == 5
                rho = y[:, 1]
                v = y[:, 2:5]

            F = rho[:, None] * v

            divF = 0.0
            for k in range(3):
                dFk = torch.autograd.grad(
                    outputs=F[:, k],
                    inputs=x,
                    grad_outputs=torch.ones_like(F[:, k]),
                    create_graph=False,
                    retain_graph=True,
                )[0][:, k]
                divF = divF + dFk

            return (divF**2).detach().cpu().numpy()

    # ------------------------------
    # Mask for axis-aligned prism (+ optional inner sphere)
    # ------------------------------
    def para_mask(xyz_np: np.ndarray) -> np.ndarray:
        xg = xyz_np[:, 0]
        yg = xyz_np[:, 1]
        zg = xyz_np[:, 2]

        outside = (
            (xg < x_min) | (xg > x_max) |
            (yg < y_min) | (yg > y_max) |
            (zg < 0.0) | (zg > zmax)
        )

        inside_sphere = np.zeros_like(xg, dtype=bool)
        if config['depot_mode'] == 'dome':
            if r_inner > 0:
                inside_sphere = (xg**2 + yg**2 + zg**2) <= r_inner**2

        return outside | inside_sphere

    # ------------------------------
    # Overlay sampled points helpers
    # ------------------------------
    def _to_np(a):
        if a is None:
            return None
        if torch.is_tensor(a):
            return a.detach().cpu().numpy()
        return np.asarray(a)

    def _scatter_on_slice(ax, pts_np, *, kind, tol):
        if pts_np is None or pts_np.size == 0:
            return

        x = pts_np[:, 0]
        y = pts_np[:, 1]
        z = pts_np[:, 2]

        if kind == "xz":
            m = np.abs(y - y_slice) <= tol
            ax.scatter(x[m], z[m], s=10, marker=".", linewidths=0)

        elif kind == "xy":
            m = np.abs(z - float(z0)) <= tol
            ax.scatter(x[m], y[m], s=10, marker=".", linewidths=0)

        elif kind == "yz":
            m = np.abs(x - x_slice) <= tol
            ax.scatter(y[m], z[m], s=10, marker=".", linewidths=0)

    pts_np = _to_np(sample_pts)

    # Predictions
    out_xz = pred(xyz_xz)
    out_xy = pred(xyz_xy)
    out_yz = pred(xyz_yz)

    # unpack
    u_xz, rho_xz = out_xz[:, 0], out_xz[:, 1]
    vx_xz, vy_xz, vz_xz = out_xz[:, 2], out_xz[:, 3], out_xz[:, 4]
    qx_xz, qy_xz, qz_xz = rho_xz * vx_xz, rho_xz * vy_xz, rho_xz * vz_xz
    speed_xz = np.sqrt(vx_xz**2 + vy_xz**2 + vz_xz**2)

    u_xy, rho_xy = out_xy[:, 0], out_xy[:, 1]
    vx_xy, vy_xy, vz_xy = out_xy[:, 2], out_xy[:, 3], out_xy[:, 4]
    qx_xy, qy_xy, qz_xy = rho_xy * vx_xy, rho_xy * vy_xy, rho_xy * vz_xy
    speed_xy = np.sqrt(vx_xy**2 + vy_xy**2 + vz_xy**2)

    u_yz, rho_yz = out_yz[:, 0], out_yz[:, 1]
    vx_yz, vy_yz, vz_yz = out_yz[:, 2], out_yz[:, 3], out_yz[:, 4]
    qy_yz, qz_yz = rho_yz * vy_yz, rho_yz * vz_yz
    speed_yz = np.sqrt(vx_yz**2 + vy_yz**2 + vz_yz**2)

    mask_xz = para_mask(xyz_xz)
    mask_xy = para_mask(xyz_xy)
    mask_yz = para_mask(xyz_yz)

    cons_xz = pred_cons(xyz_xz)
    cons_xy = pred_cons(xyz_xy)
    cons_yz = pred_cons(xyz_yz)

    def resh(a, shape, mask):
        b = a.copy()
        b[mask] = np.nan
        return b.reshape(shape)

    rho_xz_g = resh(rho_xz, X_xz.shape, mask_xz)
    u_xz_g = resh(u_xz, X_xz.shape, mask_xz)
    vx_xz_g = resh(vx_xz, X_xz.shape, mask_xz)
    vz_xz_g = resh(vz_xz, X_xz.shape, mask_xz)
    qx_xz_g = resh(qx_xz, X_xz.shape, mask_xz)
    qz_xz_g = resh(qz_xz, X_xz.shape, mask_xz)
    speed_xz_g = resh(speed_xz, X_xz.shape, mask_xz)
    cons_xz_g = resh(cons_xz, X_xz.shape, mask_xz)

    rho_xy_g = resh(rho_xy, X_xy.shape, mask_xy)
    u_xy_g = resh(u_xy, X_xy.shape, mask_xy)
    vx_xy_g = resh(vx_xy, X_xy.shape, mask_xy)
    vy_xy_g = resh(vy_xy, X_xy.shape, mask_xy)
    qx_xy_g = resh(qx_xy, X_xy.shape, mask_xy)
    qy_xy_g = resh(qy_xy, X_xy.shape, mask_xy)
    speed_xy_g = resh(speed_xy, X_xy.shape, mask_xy)
    cons_xy_g = resh(cons_xy, X_xy.shape, mask_xy)

    rho_yz_g = resh(rho_yz, Y_yz.shape, mask_yz)
    u_yz_g = resh(u_yz, Y_yz.shape, mask_yz)
    vy_yz_g = resh(vy_yz, Y_yz.shape, mask_yz)
    vz_yz_g = resh(vz_yz, Y_yz.shape, mask_yz)
    qy_yz_g = resh(qy_yz, Y_yz.shape, mask_yz)
    qz_yz_g = resh(qz_yz, Y_yz.shape, mask_yz)
    speed_yz_g = resh(speed_yz, Y_yz.shape, mask_yz)
    cons_yz_g = resh(cons_yz, Y_yz.shape, mask_yz)

    # ---- conservation display scaling ----
    use_log = True
    if use_log:
        cons_xz_show = np.log10(cons_xz_g + 1e-20)
        cons_xy_show = np.log10(cons_xy_g + 1e-20)
        cons_yz_show = np.log10(cons_yz_g + 1e-20)
        cons_title = r"$\log_{10}((\nabla\cdot(\rho v))^2)$"
    else:
        cons_xz_show = cons_xz_g
        cons_xy_show = cons_xy_g
        cons_yz_show = cons_yz_g
        cons_title = r"$(\nabla\cdot(\rho v))^2$"

    # ---- plotting ----
    fig, axs = plt.subplots(6, 3, figsize=(15, 21))

    extent_xz = [x_min, x_max, 0.0, zmax]
    extent_xy = [x_min, x_max, y_min, y_max]
    extent_yz = [y_min, y_max, 0.0, zmax]

    # tolerance about half a pixel in each slice direction
    tol_y = 2 * (y_max - y_min) / max(n - 1, 1)
    tol_z = 2 * (zmax - 0.0) / max(n - 1, 1)
    tol_x = 2 * (x_max - x_min) / max(n - 1, 1)

    # Row 0: density
    im0 = axs[0, 0].imshow(rho_xz_g, origin="lower", extent=extent_xz, aspect="auto")
    axs[0, 0].set_title(rf"Density $\rho$ (XZ @ y={y_slice:.3g})")
    axs[0, 0].set_xlabel("x")
    axs[0, 0].set_ylabel("z")
    fig.colorbar(im0, ax=axs[0, 0])

    im1 = axs[0, 1].imshow(rho_xy_g, origin="lower", extent=extent_xy, aspect="auto")
    axs[0, 1].set_title(rf"Density $\rho$ (XY @ z={z0})")
    axs[0, 1].set_xlabel("x")
    axs[0, 1].set_ylabel("y")
    fig.colorbar(im1, ax=axs[0, 1])

    im2 = axs[0, 2].imshow(rho_yz_g, origin="lower", extent=extent_yz, aspect="auto")
    axs[0, 2].set_title(rf"Density $\rho$ (YZ @ x={x_slice:.3g})")
    axs[0, 2].set_xlabel("y")
    axs[0, 2].set_ylabel("z")
    fig.colorbar(im2, ax=axs[0, 2])

    # Row 1: potential
    im3 = axs[1, 0].imshow(u_xz_g, origin="lower", extent=extent_xz, aspect="auto")
    axs[1, 0].set_title(rf"Potential $u$ (XZ @ y={y_slice:.3g})")
    axs[1, 0].set_xlabel("x")
    axs[1, 0].set_ylabel("z")
    fig.colorbar(im3, ax=axs[1, 0])

    avg_t = np.nanmean(u_xy_g)
    im4 = axs[1, 1].imshow(u_xy_g, origin="lower", extent=extent_xy, aspect="auto")
    axs[1, 1].set_title(rf"Potential $u$ (XY @ z={z0})" + f"\nAverage travel time {avg_t:.2f}")
    axs[1, 1].set_xlabel("x")
    axs[1, 1].set_ylabel("y")
    fig.colorbar(im4, ax=axs[1, 1])

    im5 = axs[1, 2].imshow(u_yz_g, origin="lower", extent=extent_yz, aspect="auto")
    axs[1, 2].set_title(rf"Potential $u$ (YZ @ x={x_slice:.3g})")
    axs[1, 2].set_xlabel("y")
    axs[1, 2].set_ylabel("z")
    fig.colorbar(im5, ax=axs[1, 2])

    # Row 2: velocity quiver
    step_full = max(n // 30, 1)

    axs[2, 0].quiver(
        X_xz[::step_full, ::step_full],
        Z_xz[::step_full, ::step_full],
        vx_xz_g[::step_full, ::step_full],
        vz_xz_g[::step_full, ::step_full],
    )
    axs[2, 0].set_title(rf"Velocity $v$ (XZ @ y={y_slice:.3g})")
    axs[2, 0].set_xlabel("x")
    axs[2, 0].set_ylabel("z")
    axs[2, 0].set_xlim(x_min, x_max)
    axs[2, 0].set_ylim(0, zmax)

    axs[2, 1].quiver(
        X_xy[::step_full, ::step_full],
        Y_xy[::step_full, ::step_full],
        vx_xy_g[::step_full, ::step_full],
        vy_xy_g[::step_full, ::step_full],
    )
    axs[2, 1].set_title(rf"Velocity $v$ (XY @ z={z0})")
    axs[2, 1].set_xlabel("x")
    axs[2, 1].set_ylabel("y")
    axs[2, 1].set_xlim(x_min, x_max)
    axs[2, 1].set_ylim(y_min, y_max)

    axs[2, 2].quiver(
        Y_yz[::step_full, ::step_full],
        Z_yz[::step_full, ::step_full],
        vy_yz_g[::step_full, ::step_full],
        vz_yz_g[::step_full, ::step_full],
    )
    axs[2, 2].set_title(rf"Velocity $v$ (YZ @ x={x_slice:.3g})")
    axs[2, 2].set_xlabel("y")
    axs[2, 2].set_ylabel("z")
    axs[2, 2].set_xlim(y_min, y_max)
    axs[2, 2].set_ylim(0, zmax)

    # Row 3: speed heatmap
    im_speed0 = axs[3, 0].imshow(speed_xz_g, origin="lower", extent=extent_xz, aspect="auto")
    axs[3, 0].set_title(rf"Speed $|v|$ (XZ @ y={y_slice:.3g})")
    axs[3, 0].set_xlabel("x")
    axs[3, 0].set_ylabel("z")
    fig.colorbar(im_speed0, ax=axs[3, 0])

    im_speed1 = axs[3, 1].imshow(speed_xy_g, origin="lower", extent=extent_xy, aspect="auto")
    axs[3, 1].set_title(rf"Speed $|v|$ (XY @ z={z0})")
    axs[3, 1].set_xlabel("x")
    axs[3, 1].set_ylabel("y")
    fig.colorbar(im_speed1, ax=axs[3, 1])

    im_speed2 = axs[3, 2].imshow(speed_yz_g, origin="lower", extent=extent_yz, aspect="auto")
    axs[3, 2].set_title(rf"Speed $|v|$ (YZ @ x={x_slice:.3g})")
    axs[3, 2].set_xlabel("y")
    axs[3, 2].set_ylabel("z")
    fig.colorbar(im_speed2, ax=axs[3, 2])

    # Row 4: flow quiver
    axs[4, 0].quiver(
        X_xz[::step_full, ::step_full],
        Z_xz[::step_full, ::step_full],
        qx_xz_g[::step_full, ::step_full],
        qz_xz_g[::step_full, ::step_full],
    )
    axs[4, 0].set_title(rf"Flow $q=\rho v$ (XZ @ y={y_slice:.3g})")
    axs[4, 0].set_xlabel("x")
    axs[4, 0].set_ylabel("z")
    axs[4, 0].set_xlim(x_min, x_max)
    axs[4, 0].set_ylim(0, zmax)

    axs[4, 1].quiver(
        X_xy[::step_full, ::step_full],
        Y_xy[::step_full, ::step_full],
        qx_xy_g[::step_full, ::step_full],
        qy_xy_g[::step_full, ::step_full],
    )
    axs[4, 1].set_title(rf"Flow $q=\rho v$ (XY @ z={z0})")
    axs[4, 1].set_xlabel("x")
    axs[4, 1].set_ylabel("y")
    axs[4, 1].set_xlim(x_min, x_max)
    axs[4, 1].set_ylim(y_min, y_max)

    axs[4, 2].quiver(
        Y_yz[::step_full, ::step_full],
        Z_yz[::step_full, ::step_full],
        qy_yz_g[::step_full, ::step_full],
        qz_yz_g[::step_full, ::step_full],
    )
    axs[4, 2].set_title(rf"Flow $q=\rho v$ (YZ @ x={x_slice:.3g})")
    axs[4, 2].set_xlabel("y")
    axs[4, 2].set_ylabel("z")
    axs[4, 2].set_xlim(y_min, y_max)
    axs[4, 2].set_ylim(0, zmax)

    # Row 5: conservation heatmap (+ overlay sampled points)
    im6 = axs[5, 0].imshow(cons_xz_show, origin="lower", extent=extent_xz, aspect="auto")
    _scatter_on_slice(axs[5, 0], pts_np, kind="xz", tol=tol_y)
    axs[5, 0].set_title(f"Conservation loss (XZ)\n{cons_title}")
    axs[5, 0].set_xlabel("x")
    axs[5, 0].set_ylabel("z")
    fig.colorbar(im6, ax=axs[5, 0])

    im7 = axs[5, 1].imshow(cons_xy_show, origin="lower", extent=extent_xy, aspect="auto")
    _scatter_on_slice(axs[5, 1], pts_np, kind="xy", tol=tol_z)
    axs[5, 1].set_title(f"Conservation loss (XY)\n{cons_title}")
    axs[5, 1].set_xlabel("x")
    axs[5, 1].set_ylabel("y")
    fig.colorbar(im7, ax=axs[5, 1])

    im8 = axs[5, 2].imshow(cons_yz_show, origin="lower", extent=extent_yz, aspect="auto")
    _scatter_on_slice(axs[5, 2], pts_np, kind="yz", tol=tol_x)
    axs[5, 2].set_title(f"Conservation loss (YZ)\n{cons_title}")
    axs[5, 2].set_xlabel("y")
    axs[5, 2].set_ylabel("z")
    fig.colorbar(im8, ax=axs[5, 2])

    plt.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, dpi=250)

    if show:
        plt.show()

    plt.close(fig)
    return fig