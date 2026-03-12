from pinn.vis.plot_point import plot_point_clouds
import matplotlib.pyplot as plt
from pinn.default.default import *


if __name__ == '__main__':
    samplers = get_default_samplers(mode='para')
    # print(samplers['cus'].r_inner)
    s_cus = samplers['cus'].sample(n=10000)

    r = np.linalg.norm(s_cus.x, axis=1)
    s_int = samplers['int'].sample(n=1000)
    s_dep = samplers['dep'].sample(n=1000)
    s_van = samplers['van'].sample(n=1000)
    plot_point_clouds([
        # s_cus, 
        s_dep, 
        # s_int, 
        s_van
    ])
    plt.show()



