from pinn.sampling.base import Sample
import numpy as np
from typing import Sequence
import matplotlib.pyplot as plt

def _get_3d_ax(ax=None, *, figsize=(8, 8)):
    if ax is not None:
        return ax.figure, ax
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    return fig, ax

def plot_point_clouds(
    samples: Sequence[Sample], 
    *, 
    ax=None, 
    colors: Sequence[object] | None = None,
    s: float = 2.0, 
    labels: Sequence[str] | None = None,
    elev: float | None = None, 
    azim: float | None = None, 
    show_axes: bool = True
):
    fig, ax = _get_3d_ax(ax)
    
    for i, sample in enumerate(samples):
        xyz = np.asarray(sample.x)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f'sample.x must be shape (N, 3). Got shape {xyz.shape}')
        kwargs = {"s" : s,}
        if colors is not None:
            kwargs["color"] = colors[i]
        if labels is not None:
            kwargs["label"] = labels[i]
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], **kwargs)
    
    if show_axes:
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        
    if elev is not None or azim is not None:
        ax.view_init(
            elev=elev if elev is not None else ax.elev,
            azim=azim if azim is not None else ax.azim,
        )
    return fig, ax 

def save_fig(fig, path:str, *, dpi : int = 300):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return 