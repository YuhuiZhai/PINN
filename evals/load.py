import torch
from pinn.models.nn import PINN
from pinn.physics.utils import transform
from pinn.default.default import get_default_device, get_default_config, get_default_PINN, get_default_samplers

@torch.no_grad()
def load_model(pt_path):
    device = get_default_device()
    ckpt = torch.load(pt_path, map_location=device)
    
    cfg = ckpt["cfg"]
    model_sd = ckpt["model"]

    nn = get_default_PINN(config=cfg)
    nn.load_state_dict(model_sd, strict=True)
    nn.eval()

    samplers = get_default_samplers(cfg=cfg)
    # for s in samplers:
    #     print(samplers[s].get_tag())
    
    return device, cfg, nn, samplers

def get_raw(pt_path, sampler_type='int', n=int(1e5)):
    device, cfg, nn, samplers = load_model(pt_path)
    x = samplers[sampler_type].sample(n).x
    x = torch.as_tensor(x, device=device, dtype=torch.float32)
    y = nn(x)    
    x_np = x.detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()                     
    return x_np, y_np


if __name__ == '__main__':
    pt_path = f'./runs/run_dome/checkpoints/1.0/step_0010000.pt'