import numpy as np
from pinn.sampling.base import Sample 
from pinn.geometry.half_dome_helper import sample_ground_annulus, sample_hemisphere_surface

class GroundBoundarySampler:
    def __init__(self, config, *, outward : str = "down", weight : float = 1.0):
        self.r_inner = float(config['r_inner'])
        self.r_outer = float(config['r_outer'])
        self.outward = outward
        self.outward = outward
        self.weight = float(weight)

    def sample(self, n, *, seed: int | None = None) -> Sample: 
        rng = np.random.default_rng(seed)
        x, normal = sample_ground_annulus(
            n, 
            self.r_inner, 
            self.r_outer, 
            rng=rng, 
            outward=self.outward
        )
        area = np.pi * (self.r_outer**2 - self.r_inner**2)
        return Sample(
            x=x, 
            meta= {
                "region": "boundary", 
                "patch": "ground_annulus", 
                "normal": normal, 
                "outward" : self.outward, 
                "area": area, 
                "r_inner": self.r_inner, 
                "r_outer": self.r_outer, 
            },
        )
        
    def get_tag(self):
        tag = f'GroundBoundarySampler: r_inner={self.r_inner}, r_outer={self.r_outer}'
        return tag
    
        
class CustomerBoundarySampler(GroundBoundarySampler):
    def __init__(self, config, *, outward = "up", weight = 1):
        super().__init__(config=config, outward=outward, weight=weight)

    def sample(self, n, *, seed = None):
        s = super().sample(n, seed=seed)
        meta = dict(s.meta)
        meta["type"] = "customer"
        return Sample(x=s.x, meta=meta)
    
    def get_tag(self):
        tag = f'CustomerBoundarySampler: r_inner={self.r_inner}, r_outer={self.r_outer}'
        return tag
    
    
class DepotBoundarySampler(GroundBoundarySampler):
    def __init__(self, config, *, outward = "down", weight = 1):
        super().__init__(config=config, outward=outward, weight=weight)

    def sample(self, n, *, seed = None):
        s = super().sample(n, seed=seed)
        meta = dict(s.meta)
        meta["type"] = "depot"
        return Sample(x=s.x, meta=meta)
    
    def get_tag(self):
        tag = f'DepotBoundarySampler: r_inner={self.r_inner}, r_outer={self.r_outer}'
        return tag
    
class DomeSurfaceBoundarySampler:
    def __init__(self, config, *, outward : str = "out", weight : float = 1.0):
        self.r = float(config['r_outer'])
        self.outward = outward
        self.weight = float(weight)

    def sample(self, n, *, seed: int | None = None) -> Sample: 
        rng = np.random.default_rng(seed)
        x, normal = sample_hemisphere_surface(
            n, 
            self.r, 
            rng=rng, 
            outward=self.outward
        )
        area = 2.0 * np.pi * (self.r ** 2)
        return Sample(
            x=x, 
            meta= {
                "region": "boundary", 
                "patch": "dome_surface", 
                "normal": normal, 
                "outward" : self.outward, 
                "area": area, 
                "r": self.r,  
            },
        )

    def get_tag(self):
        tag = f'DomeSurfaceBoundarySampler: r={self.r}'
        return tag