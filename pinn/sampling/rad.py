import math
import numpy as np
import torch
from pinn.physics.residual import forward_helper, residual_conservation, residual_eikonal


class Grid3D:
    def __init__(self, W, H, zmax, grid_shape):
        self.W, self.H, self.zmax = float(W), float(H), float(zmax)
        self.grid_shape = tuple(int(k) for k in grid_shape)  # (Nx,Ny,Nz)
        Nx, Ny, Nz = self.grid_shape
        self.cell_num = Nx * Ny * Nz
        self.lo = np.array([-self.W, 0.0, 0.0], dtype=np.float64)
        self.hi = np.array([0, self.H, self.zmax], dtype=np.float64)

        self.x_edges = np.linspace(self.lo[0], self.hi[0], Nx + 1)
        self.y_edges = np.linspace(self.lo[1], self.hi[1], Ny + 1)
        self.z_edges = np.linspace(self.lo[2], self.hi[2], Nz + 1)

        self.x_centers = 0.5 * (self.x_edges[:-1] + self.x_edges[1:])
        self.y_centers = 0.5 * (self.y_edges[:-1] + self.y_edges[1:])
        self.z_centers = 0.5 * (self.z_edges[:-1] + self.z_edges[1:])

        self.cell_size = (self.hi - self.lo) / np.array([Nx, Ny, Nz], dtype=np.float64)

    def cell_centers_flat(self):
        X, Y, Z = np.meshgrid(self.x_centers, self.y_centers, self.z_centers, indexing="ij")
        return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        
class RADSampler:
    def __init__(self, model, config, sampler_int):
        self.model = model
        self.config = config
        self.W = self.config['para_width']/2
        self.H = self.config['para_height']
        self.zmax = self.config['para_zmax']
        self.sampler_int = sampler_int
        self.test_num = 20000
        
        Nx = 20
        Ny = 40
        Nz = 20
        self.grid_shape = (Nx, Ny, Nz)
        self.grid = Grid3D(self.W, self.H, self.zmax, self.grid_shape)
        self.init_distribution()
        
        
    def uniform(self, n):
        x = self.sampler_int.sample(n).x        
        return x
        
    
    def loss_fn(self, x):
        x = x.requires_grad_(True)
        _, divF = residual_conservation(self.model, self.config, x)
        _, eik = residual_eikonal(self.model, self.config, x)
        return divF + eik
    
    def init_distribution(self):
        self.r = float(self.config['r_inner'])
        
        centers = self.grid.cell_centers_flat()
        r_xy = np.sqrt(centers[:, 0]**2 + centers[:, 1]**2 + centers[:, 2]**2)
        
        self.cell_allowed = r_xy >= self.r
        
        n_cells = int(np.prod(self.grid_shape))
        p = np.zeros(n_cells, dtype=np.float64)
        p[self.cell_allowed] = 1
        p_sum = p.sum()
        p /= p_sum
        self.cell_prob = p
        return 
    
    def _grid_index(self, x_np):
        # map x to cell linear ids
        lo = self.grid.lo
        hi = self.grid.hi
        gs = np.asarray(self.grid_shape, dtype=np.int64)

        u = (x_np - lo[None, :]) / (hi - lo + 1e-12)[None, :]
        u = np.clip(u, 0.0, 1.0 - 1e-15)

        idx = (u * gs[None, :]).astype(np.int64)
        idx = np.minimum(idx, gs[None, :] - 1)

        strides = np.cumprod((1,) + tuple(gs[::-1]))[:-1][::-1]  # (d,)
        idx_lin = (idx * strides[None, :]).sum(axis=1)
        return idx_lin
    
    def _cell_centers_from_lin(self, lin_ids):
        lin_ids = np.asarray(lin_ids, dtype=np.int64)
        idx_multi = np.stack(np.unravel_index(lin_ids, self.grid_shape), axis=1)  # (M,3)
        centers = self.grid.lo[None, :] + (idx_multi + 0.5) * self.grid.cell_size[None, :]
        return centers

    def update_distribution(self):
        x = self.uniform(self.test_num)
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.float32)
        device = next(self.model.parameters()).device
        x = x.to(device)
        
        divF = self.loss_fn(x)
        r = (divF**2).detach().cpu().numpy()
        x_np = x.detach().float().cpu().numpy()
        
        idx_lin = self._grid_index(x_np)
        n_cells = self.grid.cell_num
        
        cell_sum = np.zeros(n_cells, dtype=np.float64)
        cell_cnt = np.zeros(n_cells, dtype=np.int64)
        np.add.at(cell_sum, idx_lin, r)
        np.add.at(cell_cnt, idx_lin, 1)
        cell_mean = cell_sum / (cell_cnt + 1e-12)
        cell_mean[~self.cell_allowed] = 0.0
        
        allowed_ids = np.where(self.cell_allowed)[0]
        K = max(1, int(0.1*len(allowed_ids)))
        
        top_local = np.argpartition(cell_mean[allowed_ids], -K)[-K:]
        top_ids = allowed_ids[top_local]
        
        p = np.zeros(n_cells, dtype=np.float64)
        score_power = 1
        p[top_ids] = np.power(np.maximum(cell_mean[top_ids], 0.0), float(score_power)) + 1e-18
        p[~self.cell_allowed] = 0.0

        if p.sum() <= 0:
            p[self.cell_allowed] = 1.0

        p /= p.sum()
        self.cell_prob = p

        return {
            "cell_mean": cell_mean,
            "cell_cnt": cell_cnt,
            "top_ids": top_ids,
        } 
            
    def sample(self, n, *, seed=0, mix_adaptive=0.2, jitter_frac=0.25, max_tries=20):
        n = int(n)
        n_adp = int(round(mix_adaptive * n))
        n_uni = n - n_adp

        # 1) uniform part (already feasible)
        x_uni = self.uniform(n_uni)
        if not torch.is_tensor(x_uni):
            x_uni = torch.tensor(x_uni, dtype=torch.float32)

        if n_adp <= 0:
            return x_uni.to(next(self.model.parameters()).device)

        # 2) adaptive part
        rng = np.random.default_rng(seed)
        cell_ids = rng.choice(self.grid.cell_num, size=n_adp, replace=True, p=self.cell_prob)
        centers = self._cell_centers_from_lin(cell_ids)

        jitter_std = jitter_frac * self.grid.cell_size
        noise = rng.normal(0.0, jitter_std[None, :], size=(n_adp, 3))
        x_adp = centers + noise
        x_adp = np.clip(x_adp, self.grid.lo[None, :], self.grid.hi[None, :])

        def allowed_mask(x_np):
            r = np.sqrt(x_np[:,0]**2 + x_np[:,1]**2 + x_np[:,2]**2)
            return r >= self.r

        mask = allowed_mask(x_adp)
        tries = 0
        while (not mask.all()) and tries < max_tries:
            bad = np.where(~mask)[0]
            cell_ids = rng.choice(self.grid.cell_num, size=len(bad), replace=True, p=self.cell_prob)
            centers = self._cell_centers_from_lin(cell_ids)
            noise = rng.normal(0.0, jitter_std[None, :], size=(len(bad), 3))
            x_new = centers + noise
            x_new = np.clip(x_new, self.grid.lo[None, :], self.grid.hi[None, :])
            x_adp[bad] = x_new
            mask = allowed_mask(x_adp)
            tries += 1

        x_all = np.concatenate([x_uni.detach().cpu().numpy(), x_adp], axis=0)
        x_all = torch.tensor(x_all, dtype=torch.float32, device=next(self.model.parameters()).device)
        return x_all