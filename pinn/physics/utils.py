import torch 
import torch.nn.functional as F
import numpy as np
import math 
from pinn.physics.gate import gate_rect_xy, gate_z_ground

def _assert_shape(name, t, shape):
    # shape can include None as a wildcard
    if t is None:
        return
    assert t.dim() == len(shape), f"{name}.dim()={t.dim()} expected {len(shape)}"
    for i, s in enumerate(shape):
        if s is None:
            continue
        assert t.size(i) == s, f"{name}.shape={tuple(t.shape)} expected {shape}"

def grad_scalar(f, x):
    """
    scalar gradient
    :param f: (N, )
    :param x: (N, 3)
    """
    g = torch.autograd.grad(
        outputs=f, 
        inputs=x, 
        grad_outputs=torch.ones_like(f), 
        create_graph=True,
        retain_graph=True,
    )[0]
    return g

def div_vector(Fx, x):
    """
    Divergence
    :param Fx: (N, 3)
    :param x: (N, 3)
    return: (N, ) divergence
    """
    div = 0.0
    for k in range(3):
        div_k = torch.autograd.grad(
            outputs=Fx[:, k], 
            inputs=x, 
            grad_outputs=torch.ones_like(Fx[:, k]), 
            create_graph=True,
            retain_graph=True,
        )[0][:, k]
        div = div + div_k
    return div

def smooth_relu(s, beta=50.0):
    # smooth approx to max(s, 0)
    return F.softplus(beta * s) / beta



def get_q_out(config):
    q = float(config['q']) 
    mode = config['mode'] 
    depot_mode = config['depot_mode']
    if mode == 'dome':
        r_inner = float(config['r_inner'])
        r_outer = float(config['r_outer'])
        area_out = np.pi*r_inner**2 
        area_in = np.pi*r_outer**2 - area_out
        q_out = q * area_in / area_out
    if mode == 'para':
        if depot_mode == 'dome':
            cus_width = float(config['cus_width'])       
            H = float(config['para_height'])
            r_inner = float(config['r_inner'])        
            area_in = cus_width * H - np.pi*r_inner**2 / 2
            area_out = np.pi*r_inner**2
            q_out = q * area_in / area_out
            
        elif depot_mode == 'flat':
            cus_width = float(config['cus_width'])/2       
            H = float(config['para_height'])
            r_inner = float(config['r_inner'])        
            area_in = cus_width * H
            area_out = r_inner**2
            q_out = q * area_in / area_out    
    return q_out

def get_rho_in_out(config, mode='out'):
        
    def flux_from_rho(config, rho):
        return rho*speed_scale(config, rho)
    
    def rho_from_q_bisect(config, q, rho_lo=0.0, rho_hi=0.5, tol=1e-8, max_iter=200):
        if not torch.is_tensor(q):
            q = torch.tensor(float(q), dtype=torch.float32)

        rho_lo = torch.tensor(float(rho_lo), dtype=q.dtype, device=q.device)
        rho_hi = torch.tensor(float(rho_hi), dtype=q.dtype, device=q.device)

        def f(rho):
            return flux_from_rho(config, rho) - q

        flo = f(rho_lo)
        fhi = f(rho_hi)

        if torch.abs(flo) < tol:
            return rho_lo
        if torch.abs(fhi) < tol:
            return rho_hi
        if flo * fhi > 0:
            raise ValueError(
                f"Root not bracketed on [{rho_lo.item()}, {rho_hi.item()}]. "
                "Try another interval."
            )

        for _ in range(max_iter):
            rho_mid = 0.5 * (rho_lo + rho_hi)
            fmid = f(rho_mid)

            if torch.abs(fmid) < tol:
                return rho_mid

            if flo * fmid <= 0:
                rho_hi = rho_mid
                fhi = fmid
            else:
                rho_lo = rho_mid
                flo = fmid
        return 0.5 * (rho_lo + rho_hi)
    
    if mode == 'out':
        if 'rho_out' in config:
            return config['rho_out']
        q = get_q_out(config)
        rho = rho_from_q_bisect(config, q)
        config['rho_out'] = rho
        return rho

    else:
        if 'rho_in' in config:
            return config['rho_in']
        q = config['q']
        rho = rho_from_q_bisect(config, q)
        config['rho_in'] = rho
        return rho

    
def transform(config):
    mode = config.get("mode", "dome")
    if mode == 'dome':
        return transform_dome(config)
    elif mode == 'para':
        return transform_para(config)

def transform_dome(config):
    eps = float(config.get("eps", 1e-8))
    rho_max = config["rho_max"]
    rho_non_dim = config["rho_non_dim"]
    a, b = config["a"], config["b"]
    r_outer = float(config['r_outer'])
    r_inner = float(config['r_inner'])
    
    def transform_(x, y):
        # factorized eikonal
        eps = 1e-6
        r = torch.linalg.norm(x, dim = 1).clamp_min(eps) 
       
        u0 = smooth_relu(r - r_inner, beta=50.0)        
        # tau = 1.0 + F.softplus(y[:, 0])                 
        tau = torch.exp(0.1 * y[:, 0])          
        u = u0 * tau
        
        if config['out_dim'] == 1:
            return u.reshape(-1, 1)
        
        # larger k means thiner zero density shell
        # k = 1
        # gate = 1 - torch.exp(-k*(r_outer-r).clamp(min=0)/r_outer)  
        
        elif config['out_dim'] == 4:
            v_dir = F.normalize(y[:, 1:], dim=1, eps=eps)
            s_raw = torch.linalg.norm(y[:, 1:], dim=1)          # (N,)
            V = torch.sigmoid(s_raw)
            v = v_dir * V[:, None]   
            return torch.cat([u[:, None], v], dim=1)
                  
        else:         
            rho_raw = y[:, 1]

            k_r = 15
            k_r = torch.tensor(k_r, device=x.device, dtype=x.dtype)
            alpha_z = 100
            d = (r_outer - r).clamp(min=0)
            gate_r = (1 - torch.exp(-k_r * d / r_outer)) / (1 - torch.exp(-k_r))
            z = x[:, 2].clamp(min=0)
            gate_z = torch.sigmoid(alpha_z * (0.005 - z) / r_outer)
            gate_linear = 1 - d
            rho  = gate_linear * gate_r * gate_z * torch.sigmoid(rho_raw)
            
            # rho = gate * torch.sigmoid(rho_raw + eps)
            
            if config['out_dim'] == 2:
                return torch.cat([u[:, None], rho[:, None]], dim=1)
            
            else:
                # normalize the velocity vector
                v_dir = F.normalize(y[:, 2:5], dim=1, eps=eps)
                v = v_dir * speed_scale(config, rho).unsqueeze(1)
                return torch.cat([u[:, None], rho[:, None], v], dim=1)

    return transform_

def transform_para(config):
    eps = float(config.get("eps", 1e-8))

    W = float(config["para_width"])
    H = float(config["para_height"])
    zmax = float(config.get("para_zmax", config.get("zmax", 1.0)))

    r_inner = float(config.get("r_inner", 0.0))
    out_dim = int(config.get("out_dim", 2))
    q_in = float(config.get("q", 0))
    # gate params
    k_r = float(config.get("k_r", 15))
    z0_frac = float(config.get("z0_frac", 0.02))
    alpha_z = float(config.get("alpha_z", 100.0))

    def transform_(x, y):
        # u (keep your existing design if you want)
        eps_t = x.new_tensor(eps)
        r = torch.sqrt((x * x).sum(dim=1) + eps_t * eps_t)
        # u0 = smooth_relu(r - x.news_tensor(r_inner), beta=50.0)
        u0 = r - r_inner + eps
        # tau = torch.exp(x.new_tensor(0.8) * y[:, 0])
        tau = 0.1 * F.softplus(y[:, 0])
        u = u0 + tau 

        print(u0)
        
        if out_dim == 1:
            return u[:, None]

        rho_mag = float(config['rho_mag'])
        # rho = (x[:, 1]/H + eps) * (1 - x[:, 1]/H + eps) * (1 - x[:, 2]/zmax + eps) * torch.exp(x.new_tensor(0.05)*y[:, 1])
        
        # ypos = (x[:, 1]/H) + eps      
        # zpos = (1 - x[:, 2] / zmax) + eps      
        # rho = ypos * F.softplus(y[:, 1])
        rho = torch.sigmoid(y[:, 1]) * 0.5
        
        # rho = torch.sigmoid(y[:, 1])
        if out_dim == 2:
            return torch.cat([u[:, None], rho[:, None]], dim=1)

        # out_dim >= 5: [u, rho, v]
        # v0 = -F.normalize(x, dim=1, eps=1e-8)
        if config['norm']:            
            v_dir = F.normalize(y[:, 2:], dim=1, eps=1e-8)  
            v = v_dir * speed_scale(config, rho).unsqueeze(1)
        else:
            v = y[:, 2:]
        return torch.cat([u[:, None], rho[:, None], v], dim=1)

    return transform_


def forward_fields(model, config, x):
    """
    x: (N,3) requires_grad=True
    returns: u (N,), rho (N,), v (N,3)
    """
    y = model(x)  
    N = x.size(0)
    out_dim = int(config["out_dim"])
    _assert_shape("y", y, (N, out_dim))
    if out_dim == 1:
        u = y.reshape(-1, 1)
        rho = None
        v = None
        
    elif out_dim == 2:
        u = y[:, 0].reshape(-1, 1)
        rho = y[:, 1].reshape(-1, 1)    
        v = None 
        
    elif out_dim == 4:
        u = y[:, 0].reshape(-1, 1)
        rho = None
        v = y[:, 1:]
        
    else:
        u = y[:, 0].reshape(-1, 1)
        rho = y[:, 1].reshape(-1, 1)
        v = y[:, 2:5]
    
    _assert_shape("u", u, (N, 1))
    _assert_shape("rho", rho, (N, 1))
    _assert_shape("v", v, (N, 3))
    return u, rho, v

def get_rho_from_v(model, config, v):
    a = float(config["a"])
    b = float(config["b"])
    rho_max = float(config["rho_max"])
    eps = 1e-2

    # speed should represent FD speed in (0,1)
    speed = torch.linalg.norm(v, dim=1)                # (N,)
    speed = speed.clamp(min=eps, max=1.0 - eps)

    rho = b - torch.logit(speed) / (a + eps)           # (N,)
    rho = rho.clamp(min=0.0, max=rho_max)
    rho = rho.reshape(-1, 1)
    return rho

def get_velocity(model, config, x, u, rho, mode='1'):  
    du = grad_scalar(u, x)
    # V  = speed_scale(config, rho).unsqueeze(1)
    if mode == '1':
        V  = speed_scale(config, rho)
    
    elif mode == '2':
        V  = speed_scale_2(config, rho)
        
    elif mode == '3':
        V = 1
        
    grad_norm = torch.linalg.norm(du, dim=1, keepdim=True)
    v = -V * du / (grad_norm + 1e-8)    
    return v

def get_rho_and_v(model, config, x, u, eps_grad=1e-3, epsV=1e-4):
    if u.ndim == 2:
        u = u[:, 0]  # (N,)

    du = grad_scalar(u, x)                               # (N,3)
    du_norm = torch.linalg.norm(du, dim=1, keepdim=True) # (N,1)

    du_norm_eps = torch.sqrt(du_norm**2 + eps_grad**2)   # smooth floor
    V = 1.0 / du_norm_eps                                # (N,1)

    # clamp to keep inverse FD well-defined AND gradients bounded
    V = V.clamp(min=epsV, max=1.0 - epsV)

    v = -V * du / (du_norm_eps)                           # (N,3)

    rho = speed_scale_inv(config, V)                     # (N,1)
    return rho, v, V
    
def speed_scale(config, rho):
    a = float(config["a"])
    b = float(config["b"])
    rho_mag = float(config["rho_mag"])
    # stable: 1/(1+exp(a*rho-a*b)) == sigmoid(a*(b-rho))
    return torch.sigmoid(a * (b - rho)) 

def speed_scale_2(config, rho):
    a = float(config["a"])
    b = float(config["b"])
    k = 1   # larger => stronger early drop
    m = 0.9   # < 1 => more early-sensitive
    eps = float(config.get("eps", 1e-8))

    rho = rho.clamp_min(0.0)
    gate = torch.sigmoid(a * (b - rho))
    early = torch.exp(-k * (rho + eps).pow(m))
    return gate * early

def speed_scale_inv(config, V, eps=1e-4):
    a, b = config["a"], config["b"]
    V = V.clamp(min=eps, max=1.0 - eps)
    logit = torch.log1p(-V) - torch.log(V)               # = log(1/V - 1)
    rho = b + logit / a
    # if you need physical bounds:
    rho = rho.clamp(min=eps)
    return rho
