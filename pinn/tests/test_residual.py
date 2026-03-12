import torch
from pinn.geometry.half_dome_interior import HalfDomeInteriorSampler
from pinn.geometry.half_dome_boundary import DepotBoundarySampler, CustomerBoundarySampler
from pinn.default.default import *
from pinn.physics.residual import *

def quick_test_residuals():
    device = get_default_device()
    config = get_default_config()
    nn = get_default_PINN().train()
    
    # get interior points
    n = 2048
    
    sampler = HalfDomeInteriorSampler(config)
    x = sampler.sample(n, seed=0).x
    x = torch.tensor(x, dtype=torch.float32).to(device).requires_grad_(True)

    # compute residual losses
    L_eik = residual_eikonal(nn, config, x)
    L_con = residual_conservation(nn, config, x)
    
    sampler_cus = CustomerBoundarySampler(config)
    x_cus = sampler_cus.sample(n, seed=0).x
    x_cus = torch.tensor(x_cus, dtype=torch.float32).to(device)
    L_cus = residual_customer(nn, config, x)

    sampler_dep = DepotBoundarySampler(config)
    x_dep = sampler_dep.sample(n, seed=0).x
    x_dep = torch.tensor(x_dep, dtype=torch.float32).to(device)
    L_dep = residual_depot(nn, config, x)

    print("L_eik:", float(L_eik.detach().cpu()))
    print("L_con:", float(L_con.detach().cpu()))
    print("L_cus:", float(L_cus.detach().cpu()))
    print("L_dep:", float(L_dep.detach().cpu()))

    # backward check (critical)
    total = L_eik + L_con + L_cus + L_dep
    nn.zero_grad(set_to_none=True)
    total.backward()

    # gradient sanity: at least one parameter has finite grad
    grads = []
    for p in nn.parameters():
        if p.grad is not None:
            grads.append(p.grad.detach())
    assert len(grads) > 0, "no grads propagated"
    gnorm = torch.sqrt(sum([(g*g).sum() for g in grads]))
    assert torch.isfinite(gnorm), "grad norm not finite"

    print("grad_norm:", float(gnorm.cpu()))
    print("✅ residual test passed")
    
    
if __name__ == '__main__':
    quick_test_residuals()