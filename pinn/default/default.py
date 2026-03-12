import numpy as np
import yaml
from pinn.models.nn import PINN
from pinn.physics.utils import transform
import torch
from pinn.geometry.half_dome_boundary import DepotBoundarySampler, CustomerBoundarySampler, DomeSurfaceBoundarySampler
from pinn.geometry.half_dome_interior import HalfDomeInteriorSampler
from pinn.geometry.para_boundary import ParallelCustomerSampler, ParallelDepotSampler, ParallelVanishSampler
from pinn.geometry.para_interior import ParallelInteriorSampler
from pinn.train.rec import MetricRecorder
from pinn.sampling.rad import RADSampler
from pinn.physics.residual import *

def get_default_device():
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    return device

def get_default_config(mode='dome'):
    if mode == 'dome':
        with open("./pinn/configs/default.yaml", "r") as f:
            cfg = yaml.safe_load(f)
    elif mode == 'para':
        with open("./pinn/configs/default_para.yaml", "r") as f:
            cfg = yaml.safe_load(f)    
    return cfg


def get_run_config(mode='dome'):
    if mode == 'dome':
        with open("./pinn/configs/run_dome.yaml", "r") as f:
            cfg = yaml.safe_load(f)
    elif mode == 'para':
        with open("./pinn/configs/run_para.yaml", "r") as f:
            cfg = yaml.safe_load(f)    
    return cfg

def get_default_PINN(mode='dome', config=None):
    if config is None:
        config = get_default_config(mode)
    net = PINN(
        in_dim=3, out_dim=config['out_dim'],
        width=config['width'], depth=config['depth'],
        activation=config['activation'],
        fourier_dim=config['fourier_dim'], fourier_sigma=config['fourier_sigma'],
        output_transform=transform(config),
        device=get_default_device(),
        Lx = config['para_width']/2,
        Ly = config['para_height'],
        Lz = config['para_zmax'], 
    )
    return net


def get_default_samplers(mode='dome', cfg=None):
    
    def uniform_sample(n, *, seed):
        x = s_int.sample(n, seed=seed).x
        return x
     
    if cfg is None:
        cfg = get_default_config(mode)
    
    if mode == 'dome':
        cfg_ = cfg.copy()
        r_outer = float(cfg['r_outer'])
        cfg_['r_outer'] = cfg['r_inner']
        cfg_['r_inner'] = 0
        s_int = HalfDomeInteriorSampler(cfg)
        # s_dep = DomeSurfaceBoundarySampler(cfg_)
        s_dep = DepotBoundarySampler(cfg_)
        s_cus = CustomerBoundarySampler(cfg)
        s_sur = DomeSurfaceBoundarySampler(cfg)
        s_rad = RADSampler(
            bounds=[(-r_outer, r_outer), (-r_outer, r_outer), (0, r_outer)],
            grid_shape=(40, 40, 20),
            uniform_sample_fn=uniform_sample,
            loss_fn=residual_conservation,
            device=get_default_device(),
            jitter_frac=0.35,   # spread around selected cells
            topk_frac=0.10,     # focus on top 10% cells
            mix_adaptive=0.50,  # 50% adaptive, 50% uniform
        )
        return {
            'int': s_int, 
            'dep': s_dep, 
            'cus': s_cus, 
            'van': s_sur,
            'rad': s_rad, 
        }
    
    elif mode == 'para':
        s_int = ParallelInteriorSampler(cfg)
        s_dep = ParallelDepotSampler(cfg)
        s_cus = ParallelCustomerSampler(cfg)
        s_van = ParallelVanishSampler(cfg)
        return {
            'int': s_int, 
            'dep': s_dep, 
            'cus': s_cus, 
            'van' : s_van,
        }
        

def get_default_w():
    return {
        'eik': 1, 
        'con': 1,
        'dep': 1, 
        'cus': 1, 
        'den' : 1,
        'van' : 1,
        'wal' : 1, 
        'dnc' : 1,
    }
    
    
def get_default_rec(cfg=None):
    if cfg is not None:
        rec = MetricRecorder(out_dir = cfg['loss_dir'])
    else:
        rec = MetricRecorder()    
    return rec


