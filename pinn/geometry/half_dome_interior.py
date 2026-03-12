# pinn/sampling/interior.py
import numpy as np
from pinn.sampling.base import Sample
from pinn.geometry.half_dome_helper import sample_interior, sample_vertical_annulus_volume
 

class HalfDomeInteriorSampler:
    def __init__(self, config, *, z_max: float | None = None):
        self.r_inner = config['r_inner']
        self.r_outer = config['r_outer']
        self.z_max = z_max

    def sample(self, n: int, *, seed: int | None = None) -> Sample:
        rng = np.random.default_rng(seed)
        x = sample_interior(n, self.r_inner, self.r_outer, rng=rng)
        x_flat = sample_interior(n*10, self.r_inner, self.r_outer, rng=rng, z_max=0.1)
        # x_around = sample_interior(n*10, self.r_inner, self.r_inner*2, rng=rng)
        x_center = sample_interior(n*10, self.r_inner, self.r_inner*2, rng=rng)
        # x_col = sample_vertical_annulus_volume(n*10, self.r_inner, self.r_inner*2, z_max=0.2, rng=rng)
        x = np.concatenate((x, x_flat, x_center), axis=0)
        
        return Sample(
            x=x,
            meta={
                "region": "interior",
                "patch": "half_dome",
                "r_outer": self.r_outer,
                "r_inner": self.r_inner,
                "z_max": self.z_max,
            },
        )
    def get_tag(self):
        tag = f'HalfDomeInteriorSampler: r_inner={self.r_inner}, r_outer={self.r_outer}'
        return tag
    