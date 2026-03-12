# pinn/sampling/interior.py
import numpy as np
from pinn.sampling.base import Sample
from pinn.geometry.para_helper import sample_ground_parallelogram, \
    sample_hemisphere_surface, sample_parallelogram, sample_dome
 

class ParallelInteriorSampler:
    def __init__(self, config):
        self.width = config['para_width']
        self.height = config['para_height']
        self.zmax = config['para_zmax']
        self.alpha = config['alpha']
        self.r_inner = config['r_inner']
        self.depot_mode = config['depot_mode']
        self.vanish_off = config['vanish_off']        
        
    def sample(self, n: int, *, seed: int | None = None) -> Sample:
        rng = np.random.default_rng(seed)
        
        x1, _ = sample_parallelogram(n, self.width, self.height, self.zmax, 
                                     self.alpha, rng=rng, r_inner=self.r_inner,
                                     depot_mode=self.depot_mode,
                                     vanish_off=self.vanish_off)
        
        # x2, _ = sample_parallelogram(n*10, self.width, self.height, self.r_inner*2, self.alpha, rng=rng, r_inner=self.r_inner) 
        # x3, _ = sample_parallelogram(n*5, self.width/2, self.height/5, self.r_inner*2, self.alpha, rng=rng, r_inner=self.r_inner) 
        x = np.concatenate((x1, 
                            # x3,
                            # x3, x4, x5, x6, x7, x8
                            ), axis=0)
        # x = x[x[:, 0] <= 0]
        return Sample(
            x=x,
            meta={
                "region": "interior",
                "patch": "parallel",
                "width": self.width,
                "height": self.height,
                "z_max": self.zmax,
                "alpha": self.alpha,
            },
        )
        
    def get_tag(self):
        tag = f'ParallelInteriorSampler: r_inner={self.r_inner}, w={self.width}, h={self.height}'
        return tag
    