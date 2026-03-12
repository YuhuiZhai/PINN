import os
import torch
import torch.nn as nn
from pinn.models.nn import PINN
from pinn.default.default import *
from pinn.vis.plot_plane_dome import plot_plane_6

def main():
    device = get_default_device()
    config = get_default_config()
    nn = get_default_PINN()
    model = nn.eval()
    # run plot + save
    out_dir = "./pinn/tmp_viz"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "planes_test.png")

    fig = plot_plane_6(
        model,
        config=config,
        n=100,
        z0=0,
        device=device,
        savepath=out_path,
        show=False,   
    )

    print("Saved:", out_path)
    print("✅ viz test passed")
    return 


if __name__ == '__main__':
    main()