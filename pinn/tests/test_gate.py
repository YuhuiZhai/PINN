import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from pinn.default.default import get_default_config

def test_gate(config=None, *, savepath=None, show=False):
    if config is None:
        config = get_default_config()

    k_r = float(config['k_r'])
    alpha_z = float(config['alpha_z'])
    r_outer = float(config['r_outer'])
    z_cut = float(config['z0_frac'])

    n = 400
    xs = np.linspace(-r_outer, r_outer, n)
    zs = np.linspace(0.0, r_outer, n)
    X, Z = np.meshgrid(xs, zs)

    R = np.sqrt(X**2 + Z**2)
    d = np.clip(r_outer - R, 0.0, None)

    den = (1.0 - np.exp(-k_r))
    gate_r = (1.0 - np.exp(-k_r * d / r_outer)) / den
    gate_z = 1.0 / (1.0 + np.exp(-alpha_z * (z_cut - Z) / r_outer))
    gate = gate_r * gate_z

    mask = (R > r_outer)
    gate_r[mask] = np.nan
    gate_z[mask] = np.nan
    gate[mask]   = np.nan

    fig, axs = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

    im0 = axs[0].imshow(gate_r, origin="lower", extent=[-r_outer, r_outer, 0, r_outer], aspect="auto")
    axs[0].set_title("gate_r (XZ)"); axs[0].set_xlabel("x"); axs[0].set_ylabel("z")
    plt.colorbar(im0, ax=axs[0])

    im1 = axs[1].imshow(gate_z, origin="lower", extent=[-r_outer, r_outer, 0, r_outer], aspect="auto")
    axs[1].set_title("gate_z (XZ)"); axs[1].set_xlabel("x"); axs[1].set_ylabel("z")
    plt.colorbar(im1, ax=axs[1])

    im2 = axs[2].imshow(gate, origin="lower", extent=[-r_outer, r_outer, 0, r_outer], aspect="auto")
    axs[2].set_title("gate = gate_r * gate_z (XZ)"); axs[2].set_xlabel("x"); axs[2].set_ylabel("z")
    plt.colorbar(im2, ax=axs[2])

    if savepath is not None:
        savepath = Path(savepath)
        savepath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savepath, dpi=200)

    if show:
        plt.show()

    plt.close(fig)

if __name__ == '__main__':
    test_gate(config=get_default_config(), show=True)