from pinn.default.default import *
from pinn.physics.utils import speed_scale_np
config = get_default_config()

rho = 0.8
v = speed_scale_np(config, rho)
q_out = rho * v

r_inner = float(config['r_inner'])
r_outer = float(config['r_outer'])
q_in = q_out / (0.5 * (r_outer**2 / r_inner**2 - 1.0))

print(q_in)