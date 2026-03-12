# from pinn.physics.utils import speed_scale
from pinn.default.default import *
import matplotlib.pyplot as plt
import numpy as np
from pinn.physics.utils import get_q_out
from pathlib import Path

def speed_scale_(config, rho):
    a = float(config["a"])
    b = float(config["b"])
    k = 1   # larger => stronger early drop
    m = 0.9   # < 1 => more early-sensitive
    eps = float(config.get("eps", 1e-8))

    rho = rho.clamp_min(0.0)
    gate = torch.sigmoid(a * (b - rho))
    early = torch.exp(-k * (rho + eps).pow(m))

    return gate * early

def speed_scale(config, rho):
    a = float(config["a"])
    b = float(config["b"])
    # stable: 1/(1+exp(a*rho-a*b)) == sigmoid(a*(b-rho))
    return torch.sigmoid(a * (b - rho))

def test_rho_v_q(mode='dome', *, config=None, savepath=None, show=False):
    if config is None:
        config = get_default_config(mode)
    else:
        mode = config['mode']
    print(config)
    assert mode == config['mode']
    
    rho_max = float(config.get("rho_max", 1.0))
    n = 100
    rho = torch.linspace(0.0, rho_max, n)
    s = speed_scale(config, rho).detach().cpu().numpy()
    rho = rho.detach().cpu().numpy()
    
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    axs[0].plot(rho, s)
    axs[1].plot(rho, s*rho)
    axs[0].set_xlabel(r"density $\rho$")
    axs[0].set_ylabel(r"speed scale $v(\rho)$")
    axs[1].set_xlabel(r"density $\rho$")
    axs[1].set_ylabel(r"speed scale $v(\rho)$")
    
    q_in = float(config['q'])
    q_out = get_q_out(config)
    axs[1].hlines(q_in, colors='green', xmin=0, xmax=1)
    axs[1].hlines(q_out, colors='red', xmin=0, xmax=1)
    
    
    plt.title(f"Speed-density (a={config['a']}, b={config['b']})")
    # plt.ylim(-0.05, 1.05)
    plt.grid(True)
    plt.tight_layout()
    if savepath is not None:
        savepath = Path(savepath)
        savepath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savepath, dpi=200)

    if show:
        plt.show()

    plt.close(fig)
    return

if __name__ == '__main__':
    test_rho_v_q(mode='para', show=True)