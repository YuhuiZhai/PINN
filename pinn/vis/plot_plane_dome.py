import numpy as np
import torch
import matplotlib.pyplot as plt
from pinn.physics.utils import speed_scale, get_rho_and_v, get_rho_from_v

def plot_plane_dome(
    model, 
    config, 
    *,
    n: int = 150, 
    z0: float = 0.0,
    savepath: str | None = None, 
    show: bool = True, 
    device = None
    ):
    
    if device is None:
        device = next(model.parameters()).device
    
    r = float(config['r_outer'])
    r_inner = float(config['r_inner'])
    
    xs = np.linspace(-r, r, n)
    ys = np.linspace(-r, r, n)
    zs = np.linspace(0.0, r, n)
    
    # XZ plane
    X_xz, Z_xz = np.meshgrid(xs, zs)
    Y_xz = np.zeros_like(X_xz)
    xyz_xz = np.stack([X_xz.ravel(), Y_xz.ravel(), Z_xz.ravel()], axis=1)
    
    # XY plane
    X_xy, Y_xy = np.meshgrid(xs, ys)
    Z_xy = np.full_like(X_xy, float(z0))
    xyz_xy = np.stack([X_xy.ravel(), Y_xy.ravel(), Z_xy.ravel()], axis=1)
    
    def pred(xyz_np):
        x = torch.tensor(xyz_np, dtype=torch.float32, device=device)
        if int(config["out_dim"]) == 1:
            # need gradients to compute v from u
            x = x.requires_grad_(True)
            y = model(x)                 
            u = y.reshape(-1, 1)
            rho, v, V = get_rho_and_v(model, config, x, u)
            # print(u.shape, rho.shape, v.shape)
            out = torch.cat([u, rho, v], dim=1)  # (N,5)
            return out.detach().cpu().numpy()

        elif int(config["out_dim"]) == 2:
            # need gradients to compute v from u
            x = x.requires_grad_(True)
            y = model(x)                 # (N,2) = [u, rho]
            u = y[:, 0]
            rho = y[:, 1]

            # v = -V * ∇u / ||∇u||
            du = torch.autograd.grad(
                outputs=u,
                inputs=x,
                grad_outputs=torch.ones_like(u),
                create_graph=False,
                retain_graph=False,
            )[0]                         # (N,3)

            V = speed_scale(config, rho)
            grad_norm = torch.linalg.norm(du, dim=1, keepdim=True).clamp_min(1e-8)
            v = -V[:, None] * du / grad_norm      # (N,3)
            out = torch.cat([u[:, None], rho[:, None], v], dim=1)  # (N,5)
            return out.detach().cpu().numpy()
        
        elif int(config["out_dim"]) == 4:
            y = model(x)                 
            u = y[:, 0]
            v = y[:, 1:]
            rho = get_rho_from_v(model, config, v)
            out = torch.cat([u, rho, v], dim=1)  # (N,5)
            return out.detach().cpu().numpy()

        else:
            # out_dim==5: safe to no_grad
            with torch.no_grad():
                y = model(x)             # (N,5)
                return y.detach().cpu().numpy()
            return y
    
    def pred_cons(xyz_np):
        x = torch.tensor(xyz_np, dtype=torch.float32, device=device).requires_grad_(True)
        out_dim = int(config["out_dim"])
        y = model(x)

        if out_dim == 1:
            u = y[:, 0]
            rho, v, V = get_rho_and_v(model, config, x, u)   # rho:(N,1), v:(N,3)
            rho = rho[:, 0]                                  # (N,)
        elif out_dim == 2:
            u = y[:, 0]
            rho = y[:, 1]                                    # (N,)
            du = torch.autograd.grad(
                outputs=u, inputs=x,
                grad_outputs=torch.ones_like(u),
                create_graph=False, retain_graph=True,
            )[0]                                             # (N,3)
            V = speed_scale(config, rho)                      # (N,)
            grad_norm = torch.linalg.norm(du, dim=1, keepdim=True).clamp_min(1e-8)
            v = -V[:, None] * du / grad_norm                  # (N,3)
        elif out_dim == 4:
            v = y[:, 1:]                                      # (N,3)
            rho = get_rho_from_v(model, config, v)[:, 0]      # (N,)
        else:  # out_dim == 5
            rho = y[:, 1]                                     # (N,)
            v = y[:, 2:5]                                     # (N,3)

        F = rho[:, None] * v                                  # (N,3)

        divF = 0.0
        for k in range(3):
            dFk = torch.autograd.grad(
                outputs=F[:, k], inputs=x,
                grad_outputs=torch.ones_like(F[:, k]),
                create_graph=False, retain_graph=True,
            )[0][:, k]
            divF = divF + dFk

        return (divF**2).detach().cpu().numpy()               # (N,)
        
        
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
        outside = (x*x + y*y + z*z) > (r*r)
        below = z < 0.0
        inner = (x*x + y*y + z*z) < (r_inner*r_inner)
        return outside | below | inner
    
    mask_xz = dome_mask(xyz_xz)
    mask_xy = dome_mask(xyz_xy)
    cons_xz = pred_cons(xyz_xz)
    cons_xy = pred_cons(xyz_xy)

    cons_xz_g = cons_xz.copy(); cons_xz_g[mask_xz] = np.nan; cons_xz_g = cons_xz_g.reshape(X_xz.shape)
    cons_xy_g = cons_xy.copy(); cons_xy_g[mask_xy] = np.nan; cons_xy_g = cons_xy_g.reshape(X_xy.shape)
    
    def resh(a, shape):
        a = a.copy()
        a[mask_xz if shape == X_xz.shape else mask_xy] = np.nan
        return a.reshape(shape)
    
    # masking 
    rho_xz_g = rho_xz.copy(); rho_xz_g[mask_xz] = np.nan; rho_xz_g = rho_xz_g.reshape(X_xz.shape)
    u_xz_g   = u_xz.copy();   u_xz_g[mask_xz]   = np.nan; u_xz_g   = u_xz_g.reshape(X_xz.shape)
    vx_xz_g  = vx_xz.copy();  vx_xz_g[mask_xz]  = np.nan; vx_xz_g  = vx_xz_g.reshape(X_xz.shape)
    vz_xz_g  = vz_xz.copy();  vz_xz_g[mask_xz]  = np.nan; vz_xz_g  = vz_xz_g.reshape(X_xz.shape)
    qx_xz_g  = qx_xz.copy();  qx_xz_g[mask_xz]  = np.nan; qx_xz_g  = qx_xz_g.reshape(X_xz.shape)
    qz_xz_g  = qz_xz.copy();  qz_xz_g[mask_xz]  = np.nan; qz_xz_g  = qz_xz_g.reshape(X_xz.shape)

    rho_xy_g = rho_xy.copy(); rho_xy_g[mask_xy] = np.nan; rho_xy_g = rho_xy_g.reshape(X_xy.shape)
    u_xy_g   = u_xy.copy();   u_xy_g[mask_xy]   = np.nan; u_xy_g   = u_xy_g.reshape(X_xy.shape)
    vx_xy_g  = vx_xy.copy();  vx_xy_g[mask_xy]  = np.nan; vx_xy_g  = vx_xy_g.reshape(X_xy.shape)
    vy_xy_g  = vy_xy.copy();  vy_xy_g[mask_xy]  = np.nan; vy_xy_g  = vy_xy_g.reshape(X_xy.shape)
    qx_xy_g  = qx_xy.copy();  qx_xy_g[mask_xy]  = np.nan; qx_xy_g  = qx_xy_g.reshape(X_xy.shape)
    qy_xy_g  = qy_xy.copy();  qy_xy_g[mask_xy]  = np.nan; qy_xy_g  = qy_xy_g.reshape(X_xy.shape)
    
    # qmag_xz = np.sqrt(qx_xz_g**2 + qz_xz_g**2)          # (n,n)
    # qmag_xy = np.sqrt(qx_xy_g**2 + qy_xy_g**2)          # (n,n)
    # qmax_xz = max(np.nanmax(qmag_xz), 1e-12)
    # qmax_xy = max(np.nanmax(qmag_xy), 1e-12)

    # qx_xz_g, qz_xz_g = qx_xz_g / qmax_xz, qz_xz_g / qmax_xz
    # qx_xy_g, qy_xy_g = qx_xy_g / qmax_xy, qy_xy_g / qmax_xy

        # -----------------------------
    # Plotting (full + zoom columns)
    # -----------------------------
    zoom_r = min(r, 3.0 * r_inner)  # zoom radius (cap at outer radius)

    # Helper for shared color scaling (consistent between full and zoom)
    def nan_minmax(a):
        return np.nanmin(a), np.nanmax(a)

    rho_vmin, rho_vmax = nan_minmax(rho_xz_g)  # or combine xz/xy if you prefer
    u_vmin,   u_vmax   = nan_minmax(u_xz_g)

    def nan_minmax(a):
        return np.nanmin(a), np.nanmax(a)

    rho_vmin, rho_vmax = nan_minmax(rho_xz_g)
    u_vmin,   u_vmax   = nan_minmax(u_xz_g)

    # conservation: use log for visibility (optional)
    use_log = True
    if use_log:
        cons_xz_show = np.log10(cons_xz_g + 1e-20)
        cons_xy_show = np.log10(cons_xy_g + 1e-20)
        cons_title = r"$\log_{10}((\nabla\cdot(\rho v))^2)$"
    else:
        cons_xz_show = cons_xz_g
        cons_xy_show = cons_xy_g
        cons_title = r"$(\nabla\cdot(\rho v))^2$"

    cmin = np.nanmin([np.nanmin(cons_xz_show), np.nanmin(cons_xy_show)])
    cmax = np.nanmax([np.nanmax(cons_xz_show), np.nanmax(cons_xy_show)])

    fig, axs = plt.subplots(5, 2, figsize=(10, 18))
    # cols: 0 = full XZ, 1 = full XY

    # ---- Row 0: density ----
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

    # ---- Row 1: potential ----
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

    # ---- Row 2: velocity quiver ----
    step_full = max(n // 30, 1)
    
    axs[2, 0].quiver(X_xz[::step_full, ::step_full], Z_xz[::step_full, ::step_full],
                    vx_xz_g[::step_full, ::step_full], vz_xz_g[::step_full, ::step_full])
    axs[2, 0].set_title("Velocity v (XZ)")
    axs[2, 0].set_xlabel("x"); axs[2, 0].set_ylabel("z")
    axs[2, 0].set_xlim(-r, r); axs[2, 0].set_ylim(-0.05, r)

    axs[2, 1].quiver(X_xy[::step_full, ::step_full], Y_xy[::step_full, ::step_full],
                    vx_xy_g[::step_full, ::step_full], vy_xy_g[::step_full, ::step_full])
    axs[2, 1].set_title(f"Velocity v (XY, z={z0})")
    axs[2, 1].set_xlabel("x"); axs[2, 1].set_ylabel("y")
    axs[2, 1].set_xlim(-r, r); axs[2, 1].set_ylim(-r, r)

    # ---- Row 3: flow quiver ----
    axs[3, 0].quiver(X_xz[::step_full, ::step_full], Z_xz[::step_full, ::step_full],
                    qx_xz_g[::step_full, ::step_full], qz_xz_g[::step_full, ::step_full])
    axs[3, 0].set_title("Flow q (XZ)")
    axs[3, 0].set_xlabel("x"); axs[3, 0].set_ylabel("z")
    axs[3, 0].set_xlim(-r, r); axs[3, 0].set_ylim(-0.05, r)

    axs[3, 1].quiver(X_xy[::step_full, ::step_full], Y_xy[::step_full, ::step_full],
                    qx_xy_g[::step_full, ::step_full], qy_xy_g[::step_full, ::step_full])
    axs[3, 1].set_title(f"Flow q (XY, z={z0})")
    axs[3, 1].set_xlabel("x"); axs[3, 1].set_ylabel("y")
    axs[3, 1].set_xlim(-r, r); axs[3, 1].set_ylim(-r, r)

    # ---- Row 4: conservation loss heatmap ----
    im4 = axs[4, 0].imshow(cons_xz_show, origin="lower", extent=[-r, r, 0, r], aspect="auto",
                        vmin=cmin, vmax=cmax)
    axs[4, 0].set_title(f"Conservation loss (XZ)\n{cons_title}")
    axs[4, 0].set_xlabel("x"); axs[4, 0].set_ylabel("z")
    axs[4, 0].set_ylim(-0.05, r)
    fig.colorbar(im4, ax=axs[4, 0])

    im5 = axs[4, 1].imshow(cons_xy_show, origin="lower", extent=[-r, r, -r, r], aspect="equal",
                        vmin=cmin, vmax=cmax)
    axs[4, 1].set_title(f"Conservation loss (XY, z={z0})\n{cons_title}")
    axs[4, 1].set_xlabel("x"); axs[4, 1].set_ylabel("y")
    fig.colorbar(im5, ax=axs[4, 1])
    plt.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, dpi=250)

    plt.close(fig)
    return fig

