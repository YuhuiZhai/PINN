import numpy as np
from pinn.default.default import *
def avg_distance_rect_minus_circle_mc(
    xmin, xmax, ymin, ymax,
    cx, cy, r,
    n_samples=200000,
    seed=0
):
    rng = np.random.default_rng(seed)

    x = rng.uniform(xmin, xmax, size=n_samples)
    y = rng.uniform(ymin, ymax, size=n_samples)

    dist_to_center = np.sqrt((x - cx)**2 + (y - cy)**2)
    mask = dist_to_center >= r   # keep points outside circle

    if mask.sum() == 0:
        raise ValueError("No sampled points lie in rectangle minus circle.")

    dist_to_circle = dist_to_center[mask] - r
    avg_dist = dist_to_circle.mean()

    rect_area = (xmax - xmin) * (ymax - ymin)
    area_est = rect_area * mask.mean()

    return avg_dist, area_est, mask.sum()

if __name__ == "__main__":
    config = get_default_config(mode='para')
    cus_w = config['cus_width']
    cus_h = config['para_height']
    r = config['r_inner']
    avg_dist, area_est, n_used = avg_distance_rect_minus_circle_mc(
        xmin=-cus_w/2, xmax=cus_w/2,
        ymin=0.0, ymax=cus_h,
        cx=0.0, cy=0.0,
        r=r,
        n_samples=300000,
        seed=42
    )

    print("Monte Carlo average distance =", avg_dist)
    print("Estimated feasible area      =", area_est)
    print("Accepted samples             =", n_used)