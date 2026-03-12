import os
import time
import torch
import matplotlib
from tqdm import tqdm
from pinn.models.nn import PINN
from pinn.physics.utils import transform
from pinn.physics.residual import *
from pinn.default.default import *
from pinn.vis.plot_plane_para import plot_plane_para
from pinn.vis.plot_plane_dome import plot_plane_dome
from pinn.vis.plot_plane_prob import plot_plane_prob
from pinn.train.balance import balance_by_grad_norm
from pinn.train.rec import MetricRecorder

torch.autograd.set_detect_anomaly(True)
matplotlib.use('Agg')

def to_tensor(x, device):
    if torch.is_tensor(x):
        t = x
    else:
        t = torch.tensor(x, dtype=torch.float32)
    return t.to(device)

def load_ckpt(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["cfg"]

    nn = get_default_PINN()  # must match cfg/transform/architecture you used
    nn.load_state_dict(ckpt["model"])
    nn.to(device)
    nn.train()

    start_step = int(ckpt.get("step", 0))
    return nn, cfg, start_step

def sample_points(sampler, n, seed, device):
    out = sampler.sample(n, seed=seed)
    if hasattr(out, "x"):
        x = out.x
        meta = getattr(out, "meta", None)
    else:
        x = out
        meta = None
    x = to_tensor(x, device)
    return x, meta

def stack_x(*items, device=None, dtype=torch.float32):
    out = []
    for item in items:
        if item is None:
            continue
        if hasattr(item, "x"):          # Sample
            item = item.x
        if not torch.is_tensor(item):
            item = torch.tensor(item, dtype=dtype)
        if device is not None:
            item = item.to(device)
        out.append(item)
    return torch.cat(out, dim=0) if out else None

def save_ckpt(path, model, optim, step, cfg):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optim": optim.state_dict(),
            "cfg": cfg,
        },
        path,
    )


def train(mode, *, nn=None, cfg=None):
    def compute_loss(step, seed, w_dyn, use_fixed_w=False):
        # sample interior
        if step > rad_every:
            x_int = s_rad.sample(n_sample)
            # ensure tensor/device
            if hasattr(x_int, "x"):  # in case rad returns Sample
                x_int = x_int.x
            x_int = to_tensor(x_int, device)
        else:
            x_int, _ = sample_points(samplers["int"], n_sample*10, seed, device)

        # sample boundaries
        x_cus, _ = sample_points(samplers["cus"], n_sample, seed + 123, device)
        x_dep, _ = sample_points(samplers["dep"], n_sample, seed + 456, device)
        x_van, _ = sample_points(samplers["van"], n_sample, seed + 246, device)
        x_int = x_int.requires_grad_(True)

        L_eik, _ = residual_eikonal(nn, cfg, x_int)
        L_con, _ = residual_conservation(nn, cfg, x_int)
        L_cus = residual_customer(nn, cfg, x_cus)
        L_van = residual_vanish(nn, cfg, x_van)
        L_dep = residual_depot(nn, cfg, x_dep)
        # L_reg = residual_regular(nn, cfg, x_int)
        # L_dnc = residual_depot_customer(nn, cfg, x_cus, x_dep)
        # L_wal = residual_depot(nn, cfg, x_van)

        loss_vec = {
            "eik": L_eik, 
            "con": L_con, 
            "cus": L_cus, 
            "dep": L_dep,  
            "van": L_van,
            # "dnc": L_dnc,
            # "reg": L_reg 
            }
        # weights
        w = w_fixed if (use_fixed_w and (w_fixed is not None)) else w_dyn
        
        dome_cus_weight = 10
        
        decay_w = max(1 - step / (10000), 0.01)
        loss = (
            L_eik
            + 1 * L_con
            + 1 * L_cus
            + L_dep
            + L_van
            # + decay_w * L_reg
            # + L_dnc 
        )
        return loss, loss_vec

    
    seed = 0
    if cfg is None or nn is None:
        cfg = get_default_config(mode)
        nn = get_default_PINN(mode)
        
    device = get_default_device()
    samplers = get_default_samplers(mode, cfg)
    s_rad = RADSampler(
        nn, cfg, sampler_int=samplers['int']
    )

    print('Sampler Tag')
    for s in samplers:
        print(s)
        print('------', samplers[s].get_tag())
    
    # rad = samplers['rad']
    w_dyn = get_default_w()
    rec = get_default_rec(cfg)
    
    opt_adam = torch.optim.Adam(nn.parameters(), lr=float(cfg["lr"]))
    scheduler = torch.optim.lr_scheduler.StepLR(opt_adam, step_size=2000, gamma=0.8)
    
    # training loop
    adam_steps = int(float(cfg["adam_steps"]))
    log_every = int(cfg.get("log_every", 50))
    balance_every = int(cfg.get("balance_every", 500))
    rad_every = int(cfg.get("rad_every", 50))
    ckpt_every = int(cfg.get("ckpt_every", 1000))
    ckpt_dir = cfg.get("ckpt_dir", "checkpoints")
    t0 = time.time()
    nn.train()
    n_sample = int(float(cfg['n_sample']))
    
    # l-BFGS
    opt_lbfgs = torch.optim.LBFGS(
        nn.parameters(),
        lr=0.01,
        max_iter=5,              
        history_size=25,
        line_search_fn=None,
    )
    switch_step = adam_steps
    lbfgs_steps = int(cfg['lbfgs_steps'])
    total_step = adam_steps + lbfgs_steps
    w_fixed = None
    
    
    for step in tqdm(range(1, total_step + 1)):
        do_rad = (step >= rad_every) and (step % rad_every == 0)
    
        # ---- sample batches ----
        seed = cfg.get("seed", 0) + step
        if step <= switch_step:
            opt_adam.zero_grad(set_to_none=True)
            loss, loss_vec = compute_loss(step, seed, w_dyn, use_fixed_w=False)
            # dynamic balancing only during Adam (recommended)
            do_balance = (step == 1) or (step % balance_every == 0)
            if do_balance:
                w_dyn, _ = balance_by_grad_norm(loss_vec, list(nn.parameters()))
                # recompute after weights change
                loss, loss_vec = compute_loss(step, seed, w_dyn, use_fixed_w=False)

            rec.update(step, loss_vec)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nn.parameters(), max_norm=cfg.get("grad_clip", 1))
            opt_adam.step()
            scheduler.step()
            if step == switch_step:
                w_fixed = dict(w_dyn)
                
        else:
            x_int, _ = sample_points(samplers["int"], n_sample, seed, device)
            x_cus, _ = sample_points(samplers["cus"], n_sample, seed + 123, device)
            x_dep, _ = sample_points(samplers["dep"], n_sample, seed + 456, device)
            # x_van, _ = sample_points(samplers["van"], n_sample*10, seed + 246, device)
            def closure():
                opt_lbfgs.zero_grad(set_to_none=True)
                x_int_req = x_int.detach().requires_grad_(True)

                L_eik = residual_eikonal(nn, cfg, x_int_req)
                L_con, _ = residual_conservation(nn, cfg, x_int_req)
                L_cus = residual_customer(nn, cfg, x_cus)
                L_dep = residual_depot(nn, cfg, x_dep)

                loss = (
                    w_fixed["eik"]*L_eik 
                    + w_fixed["con"]*L_con
                    + w_fixed["cus"]*L_cus 
                    + w_fixed["dep"]*L_dep
                    # + w_fixed["van"]*L_van 
                    )

                # NaN/Inf guard
                if not torch.isfinite(loss):
                    # return a large finite scalar so strong_wolfe can backtrack
                    return torch.tensor(1e20, device=loss.device, dtype=loss.dtype)

                loss.backward()

                # Also guard gradients (optional but helpful)
                for p in nn.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        return torch.tensor(1e20, device=loss.device, dtype=loss.dtype)

                return loss
            
            loss = opt_lbfgs.step(closure)
            
            with torch.enable_grad():
                x_int_req = x_int.detach().requires_grad_(True)
                L_eik = residual_eikonal(nn, cfg, x_int_req)
                L_con = residual_conservation(nn, cfg, x_int_req)
                L_cus = residual_customer(nn, cfg, x_cus)
                L_dep = residual_depot(nn, cfg, x_dep)
                # L_van = residual_depot(nn, cfg, x_van)
                loss_vec = {
                    "eik": L_eik, 
                    "con": L_con, 
                    "cus": L_cus, 
                    # "van": L_van,
                    "dep": L_dep
                    }
            rec.update(step, loss_vec)
            

        # ---- logging ----
        if (step <= switch_step and (step % log_every == 0 or step == 1)) \
            or (step > switch_step and (step % 10 == 0)):
            dt = time.time() - t0
            nn.eval()
          
            if int(cfg["out_dim"]) <= 2:
                # need autograd for velocity from grad(u)
                savepath = os.path.join(cfg['plot_dir'], f"planes_{step:07d}.png")
                os.makedirs(os.path.dirname(savepath), exist_ok=True)
                
                if mode == "dome":
                    plot_plane_dome(nn, cfg, n=300, device=device, savepath=savepath, show=False)
                if mode == "para":
                    plot_plane_para(nn, cfg, n=300, device=device, savepath=savepath, show=False)
                
            else:
                with torch.no_grad():
                    savepath = os.path.join(cfg['plot_dir'], f"planes_{step:07d}.png")
                    os.makedirs(os.path.dirname(savepath), exist_ok=True)
                    sample_pts = s_rad.sample(n=10000)
                    plot_plane_para(nn, cfg, n=200, device=device, savepath=savepath, show=False, sample_pts=sample_pts)

            nn.train()
            rec.plot(loss_vec.keys())
        
        
        
        if step >= 3e5 and do_rad:
            # with torch.no_grad():
            s_rad.update_distribution()
        
        if step % ckpt_every == 0:
            ckpt_path = os.path.join(ckpt_dir, f"step_{step:07d}.pt")
            optim_to_save = opt_adam if step <= switch_step else opt_lbfgs
            save_ckpt(ckpt_path, nn, optim_to_save, step, cfg)
            
    final_step = total_step
    optim_to_save = opt_lbfgs if final_step > switch_step else opt_adam
    save_ckpt(os.path.join(ckpt_dir, "final.pt"), nn, optim_to_save, final_step, cfg)
    return nn

    
def run_lbfgs_from_ckpt(ckpt_path, lbfgs_steps=500, plot_every=10, n_plot=200):
    device = get_default_device()
    nn, cfg, start_step = load_ckpt(ckpt_path, device)

    samplers = get_default_samplers()
    rad = samplers["rad"]
    n_sample = int(float(cfg["n_sample"]))

    w_fixed = get_default_w()  # or your chosen fixed weights

    opt_lbfgs = torch.optim.LBFGS(
        nn.parameters(),
        lr=0.01,
        max_iter=5,
        history_size=25,
        line_search_fn=None,   # usually more stable for PINNs
    )

    plot_dir = cfg.get("plot_dir", "plots")
    os.makedirs(plot_dir, exist_ok=True)

    for k in tqdm(range(1, lbfgs_steps + 1)):
        step = start_step + k
        seed = cfg.get("seed", 0) + step

        # fixed batch for this outer step
        x_int, _ = sample_points(samplers["int"], n_sample, seed, device)
        x_cus, _ = sample_points(samplers["cus"], n_sample * 10, seed + 123, device)
        x_dep, _ = sample_points(samplers["dep"], n_sample * 10, seed + 456, device)

        def closure():
            opt_lbfgs.zero_grad(set_to_none=True)
            x_int_req = x_int.detach().requires_grad_(True)

            L_eik = residual_eikonal(nn, cfg, x_int_req)
            L_con, _ = residual_conservation(nn, cfg, x_int_req)
            L_cus = residual_customer(nn, cfg, x_cus)
            L_dep = residual_depot(nn, cfg, x_dep)
            loss = (w_fixed["eik"] * L_eik + w_fixed["con"] * L_con
                    + w_fixed["cus"] * L_cus + w_fixed["dep"] * L_dep)

            if not torch.isfinite(loss):
                return torch.tensor(1e20, device=device)

            loss.backward()
            
            with torch.enable_grad():
                x_int_req = x_int.detach().requires_grad_(True)
                L_eik = residual_eikonal(nn, cfg, x_int_req)
                L_con, _ = residual_conservation(nn, cfg, x_int_req)
                L_cus = residual_customer(nn, cfg, x_cus)
                L_dep = residual_depot(nn, cfg, x_dep)

            print("AFTER step:", float(L_eik), float(L_con), float(L_cus), float(L_dep))

            for p in nn.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    return torch.tensor(1e20, device=device)

            return loss

        opt_lbfgs.step(closure)

        # ---- plot every N LBFGS steps ----
        if (k % plot_every == 0) or (k == 1) or (k == lbfgs_steps):
            nn.eval()
            savepath = os.path.join(plot_dir, f"lbfgs_{step:07d}.png")

            if int(cfg["out_dim"]) <= 2:
                # plot may need autograd for velocity-from-grad(u)
                plot_plane_prob(nn, cfg, n=n_plot, device=device, savepath=savepath, show=False, rad=rad)
            else:
                with torch.no_grad():
                    plot_plane_prob(nn, cfg, n=n_plot, device=device, savepath=savepath, show=False)

            nn.train()

    # save final LBFGS checkpoint
    save_ckpt(
        os.path.join(cfg.get("ckpt_dir", "checkpoints"), "final_lbfgs.pt"),
        nn, opt_lbfgs, start_step + lbfgs_steps, cfg
    )

    return nn


if __name__ == '__main__':
    train(mode='para')
    # run_lbfgs_from_ckpt('./checkpoints_test/step_0020000.pt')