from evals.load import load_model, get_raw
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
# from runs.test_group import get_fix_r_var_q_group 
from pathlib import Path

def eval_avg_time(paths, 
                  xaxis_key, xaxis_label=None, 
                  title=None, show=False):
    xaxis_val = []
    u_mean = []

    for path in paths:
        # load cfg once (no need to reload every rep)
        _, cfg, _, _ = load_model(path)

        x_np, y_np = get_raw(path, sampler_type='cus', n=int(1e6))          
        u_mean.append(np.mean(y_np[:, 0]))   
        xaxis_val.append(cfg[xaxis_key])   

    xaxis_val = np.asarray(xaxis_val)
    u_mean = np.asarray(u_mean)
    
    idx = np.argsort(xaxis_val)
    xaxis_val, u_mean = xaxis_val[idx], u_mean[idx]
    
    if show:
        plt.xlabel(xaxis_label if xaxis_label else xaxis_key)
        plt.ylabel("Average travel time")
        plt.title(title)
        plt.plot(xaxis_val, u_mean)

        plt.show()
    return xaxis_val, u_mean

def vis_avg_time_envelope():
    r_list = [0.02, 0.04, 0.08, 0.16, 0.32]

    Q_all, R_all, U_all = [], [], []

    for r in r_list:
        path = f'./runs/run_dome/checkpoints/r_{r}'
        root = Path(path)
        files = [
            p for p in root.rglob("*")
            if p.is_file()
            and p.parent.name.startswith("q_")
            and p.parent.parent.name.startswith("r_")
            and "10000" in p.name
        ]

        xs, us = eval_avg_time(files, 'q', title=f'Average travel time r={r}')

        Q_all.append(np.asarray(xs, dtype=float))
        R_all.append(np.full_like(xs, r, dtype=float))
        U_all.append(np.asarray(us, dtype=float))

    Q = np.concatenate(Q_all)
    R = np.concatenate(R_all)
    U = np.concatenate(U_all)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_trisurf(Q, R, U, linewidth=0.2, antialiased=True)
    ax.set_xlabel("q")
    ax.set_ylabel("r")
    ax.set_zlabel("Avg travel time")

    plt.show()

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import griddata

def vis_avg_time_envelope_heatmap():
    # --- your discrete r values ---
    r_list = [0.02, 0.04, 0.08, 0.16, 0.32]

    # --- collect scattered (q, r, u) points ---
    Q_all, R_all, U_all = [], [], []

    for r in r_list:
        root = Path(f'./runs/run_dome/checkpoints/r_{r}')
        files = [
            p for p in root.rglob("*")
            if p.is_file()
            and p.parent.name.startswith("q_")
            and p.parent.parent.name.startswith("r_")
            and "10000" in p.name
        ]

        # xs: q values (1D), us: avg travel time (1D)
        xs, us = eval_avg_time(files, 'q', title=f'Average travel time r={r}')

        xs = np.asarray(xs, dtype=float).ravel()
        us = np.asarray(us, dtype=float).ravel()

        Q_all.append(xs)
        R_all.append(np.full(xs.shape, r, dtype=float))
        U_all.append(us)

    Q = np.concatenate(Q_all)
    R = np.concatenate(R_all)
    U = np.concatenate(U_all)

    # --- build a regular grid in (q, r) ---
    nq, nr = 250, 250
    qi = np.linspace(Q.min(), Q.max(), nq)
    ri = np.linspace(R.min(), R.max(), nr)
    Qg, Rg = np.meshgrid(qi, ri)

    # --- interpolate scattered points onto grid ---
    # linear is stable; cubic can look nicer but may create NaNs/overshoot
    Ug = griddata((Q, R), U, (Qg, Rg), method="linear")

    # fill NaNs (outside convex hull) with nearest neighbor so the heatmap is solid
    if np.isnan(Ug).any():
        Ug_nn = griddata((Q, R), U, (Qg, Rg), method="nearest")
        Ug = np.where(np.isnan(Ug), Ug_nn, Ug)

    # --- plot heatmap ---
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    im = ax.pcolormesh(Qg, Rg, Ug, shading="auto")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Avg travel time")

    # optional: overlay your actual sampled points
    ax.scatter(Q, R, s=12)

    ax.set_xlabel("q")
    ax.set_ylabel("r")
    ax.set_title("Avg travel time envelope (heatmap)")

    # OPTIONAL: if you want q increasing left->right (your 3D plot looked reversed)
    # ax.invert_xaxis()

    plt.tight_layout()
    plt.show()
    return



if __name__ == '__main__':
    vis_avg_time_envelope_heatmap()