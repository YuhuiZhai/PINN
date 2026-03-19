from pinn.physics.utils import *

def forward_helper(model, config, x):
    u, rho, v = forward_fields(model, config, x)          
    if config['out_dim'] == 1:
        rho, v, V = get_rho_and_v(model, config, x, u)
        
    if config['out_dim'] == 2:
        v = get_velocity(model, config, x, u, rho, mode='1')
    
    if config['out_dim'] == 4:
        rho = get_rho_from_v(model, config, v)
    return u, rho, v

def residual_eikonal(model, config, x):
    x = x.requires_grad_(True)
    u, rho, v = forward_helper(model, config, x)
    du = grad_scalar(u, x)
    V = torch.linalg.norm(v, dim=1, keepdim=True)
    grad_norm = torch.linalg.norm(du, dim=1, keepdim=True)

    if config["out_dim"] in (4, 5):
        # vec = (v + (V**2) * du) ** 2          
        vec = (v/(V**2 + 1e-8) + du) ** 2          
        eik_point = vec.sum(dim=1)           
        res = eik_point.mean()                
        return res, eik_point                 

    elif config["out_dim"] == 2:
        vec = (V * grad_norm - 1.0) ** 2      
        eik_point = vec.reshape(-1)           
        res = eik_point.mean()                
        return res, eik_point

def residual_conservation(model, config, x):
    eps = 1e-8
    x = x.requires_grad_(True)
    u, rho, v = forward_helper(model, config, x)
    q = float(config['q'])
    F = rho * v 
    divF = div_vector(F, x).reshape(-1, 1) 
    res = (divF**2/(rho+1e-8)).mean()
    return res, divF
    
def residual_customer(model, config, x):
    x = x.requires_grad_(True)
    u, rho, v = forward_helper(model, config, x)
    flow = rho * v
    flow_z = flow[:, 2] 
    v_z = v[:, 2]
    q_in = float(config['q'])
    rho_in = get_rho_in_out(config, mode='in')
    
    flow_loss = (((v_z - q_in/(rho + 1e-8)))**2).mean()
    # flow_loss = (
    #     (v_z * rho/rho.mean()).mean() - q_in/(rho.mean() + 1e-8)
    # )**2
    loss = flow_loss
    return loss

def residual_depot_customer(model, config, x_cus, x_dep):
    x_cus = x_cus.requires_grad_(True)
    u, rho_cus, v_cus = forward_helper(model, config, x_cus)
    flow_cus = rho_cus * v_cus
    flow_in = flow_cus[:, 2]
    
    x_dep = x_dep.requires_grad_(True)
    u, rho_dep, v_dep = forward_helper(model, config, x_dep)
    rho_dep = rho_dep.reshape(-1, 1)
    v_dep = v_dep.reshape(-1, 3)
    flow = rho_dep * v_dep                              
    r = torch.linalg.norm(x_dep, dim=1, keepdim=True)   
    n = -x_dep / (r + 1e-12)                            
    flow_out = (flow * n).sum(dim=1)                  
    
    W = float(config['para_width'])/2       
    H = float(config['para_height'])
    r_inner = float(config['r_inner'])  
    area_in = W * H - math.pi*r_inner**2/4
    area_out = math.pi*r_inner**2/2
    
    loss = (area_out*flow_out.mean())/(flow_in.mean()*area_in + 1e-8)**2
    return loss

def residual_depot(model, config, x):
    x = x.requires_grad_(True)
    u, rho, v = forward_helper(model, config, x)
    rho = rho.reshape(-1, 1)
    v   = v.reshape(-1, 3)

    flow = rho * v                              # (N,3)

    r = torch.linalg.norm(x, dim=1, keepdim=True)   # (N,1)
    depot_mode = config['depot_mode']
    
    if depot_mode == 'flat':
        q_out = get_q_out(config)
        q_y = flow[:, 1]
        loss_mean = ((q_y.mean() + q_out) / (q_out + 1e-8))**2    
    
    elif depot_mode == 'dome':
        n = -x / (r + 1e-12)                            # (N,3)
        flux_n = (flow * n).sum(dim=1)                  # (N,)

        # q_out = 0.5 * (r_outer**2 / r_inner**2 - 1.0) * q_in
        q_out = get_q_out(config)
        denom = abs(q_out) + 1e-8       
        rho_out = get_rho_in_out(config, mode='out')
        
        # m = flux_n.mean()
        flow_loss = ((flux_n.mean() - q_out) / denom)**2
        # rho_loss = ((rho.mean() - rho_out) / (rho_out))**2
        loss_mean = flow_loss
        # loss_mean = (((flux_n/(rho.mean() + 1e-8)) - q_out/(rho.mean() + 1e-8))**2).mean()
        # loss_var  = ((sink_flux - m)**2).mean() / (m*m + 1e-8)   # normalized
    return loss_mean 

    # return (((flux_n - q_out) / denom)**2).mean()

def residual_vanish(model, config, x):
    x = x.requires_grad_(True)
    u, rho, v = forward_helper(model, config, x)
    if int(config['out_dim']) == 4:
        V = torch.linalg.norm(v, dim=1, keepdim=True)
        return ((V - 1)**2).mean()
    else:
        # dome 
        q_in = float(config['q'])
        return ((rho/(q_in + 1e-8))**2).mean()

def residual_regular(model, config, x):
    x = x.requires_grad_(True)
    u, rho, v = forward_helper(model, config, x)
    
    v_opt = -F.normalize(x)
    # v_opt = torch.cat([v_opt, v.new_zeros(v.shape[0], 1)], dim=1)
    
    v_ = F.normalize(v)
    shortest_path = ((v_opt - v_)**2).mean()

    
    z = x[:, 2]
    k = 50
    no_flow = 0
    # no_flow = (rho**2).mean()
    # mask = torch.sigmoid(k * (z - float(config['r_inner'])))
    # no_flow = ((rho * mask)**2).mean()
    
    return shortest_path + no_flow

    

def residual_conservation_weak(
    model,
    config,
    x_int,
    x_bnd,
    n_bnd,          # boundary outward normals (optional), same length as x_bnd
    *,
    n_test: int = 16,    # number of test functions
    omega_scale: float = 3.0,
    weight: float = 100.0,
    seed: int | None = None,
):
    device = x_int.device
    dtype  = x_int.dtype
    r_outer = float(config['r_outer'])
    r_inner = float(config['r_inner'])
    vol = 2/3*torch.pi*(r_outer**3 - r_inner**3)
    area = 2*np.pi*r_outer**2 + 2*np.pi*r_inner**2 + np.pi*(r_outer**2 - r_inner**2)

    # --- compute F = rho * v on interior ---
    x_int = x_int.requires_grad_(True)
    u, rho, v = forward_fields(model, config, x_int)

    if int(config["out_dim"]) == 1:
        rho, v, V = get_rho_and_v(model, config, x_int, u)
    elif int(config["out_dim"]) == 2:
        v = get_velocity(model, config, x_int, u, rho)

    F_int = rho * v  # (Ni,3)
    
    x_bnd = x_bnd.requires_grad_(True)
    u_b, rho_b, v_b = forward_fields(model, config, x_bnd)

    if int(config["out_dim"]) == 1:
        rho_b, v_b, Vb = get_rho_and_v(model, config, x_bnd, u_b)
    elif int(config["out_dim"]) == 2:
        v_b = get_velocity(model, config, x_bnd, u_b, rho_b)

    F_bnd = rho_b * v_b                        # (Nb,3)
    flux_n = (F_bnd * n_bnd).sum(dim=1, keepdim=True)   # (Nb,1)

    vol = torch.as_tensor(vol, device=device, dtype=dtype)
    area = torch.as_tensor(area, device=device, dtype=dtype)

    # --- random Fourier test functions phi_k(x) = sin(w_k·x + b_k) ---
    g = torch.Generator(device=device)
    if seed is None:
        seed = 0
    g.manual_seed(int(seed))

    w = torch.randn((n_test, 3), generator=g, device=device, dtype=dtype) * omega_scale  # (K,3)
    b = 2.0 * np.pi * torch.rand((n_test, 1), generator=g, device=device, dtype=dtype)   # (K,1)

    s_int  = x_int @ w.T + b.T
    phi_i  = torch.sin(s_int)                         # (Ni,K)
    grad_i = torch.cos(s_int).unsqueeze(-1) * w       # (Ni,K,3) since ∇ sin = cos * w

    FdotGrad = (F_int.unsqueeze(1) * grad_i).sum(dim=2)     # (Ni,K)
    I_int    = -vol * FdotGrad.mean(dim=0)                  # (K,)

    s_bnd = x_bnd @ w.T + b.T
    phi_b = torch.sin(s_bnd)                            # (Nb,K)
    # boundary integral: ∫ (F·n) phi ds  ≈ area * mean_b [(F·n)phi]
    I_bnd = area * (flux_n * phi_b).mean(dim=0).squeeze(0)  # (K,)
    I = I_int + I_bnd

    # residual: mean_k I_k^2
    res = weight * (I**2).mean()
    return res

def residual_wall_noflux(model, cfg, x, *, center=None, eps=1e-12):
    """
    No-flux boundary residual on a circular/spherical wall.
    x: (N, d) points on boundary
    center: (d,) center of circle/sphere; if None, assumes centered at origin
    """
    x = x.detach().requires_grad_(True)

    if center is None:
        c = torch.zeros(x.shape[1], device=x.device, dtype=x.dtype)
    else:
        c = torch.as_tensor(center, device=x.device, dtype=x.dtype)

    # outward unit normals from geometry
    r = x - c
    n = r / (torch.linalg.norm(r, dim=1, keepdim=True) + eps)

    u, rho, _ = forward_fields(model, cfg, x)

    if int(cfg["out_dim"]) == 2:
        v = get_velocity(model, cfg, x, u, rho)
    else:
        rho, v, _ = get_rho_and_v(model, cfg, x, u)

    q = rho * v
    flux = (q * n).sum(dim=1)  # outward normal flux
    return (flux**2).mean()