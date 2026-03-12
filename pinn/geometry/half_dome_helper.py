import numpy as np

def sample_interior(
    n: int, 
    r_inner : float, 
    r_outer : float,
    *, 
    rng: np.random.Generator, 
    z_max: float | None = None
    ) -> np.ndarray:
    """Uniform-in-volume points in {||x||<=r_outer, z>=0, ||x||>=r_inner}."""
    if z_max is not None and z_max < 0:
        raise ValueError("z_max must be >= 0")

    out = []
    need = n

    while need > 0:
        m = int(np.ceil(need * 3.0))  

        v = rng.normal(size=(m, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)

        rad = r_outer * rng.random((m, 1)) ** (1.0 / 3.0)
        xyz = rad * v

        xyz = xyz[xyz[:, 2] >= 0]  

        if r_inner > 0:
            rr = np.linalg.norm(xyz, axis=1)
            xyz = xyz[rr >= r_inner]

        if z_max is not None:
            xyz = xyz[xyz[:, 2] <= z_max]

        out.append(xyz)
        need = n - sum(a.shape[0] for a in out)

    return np.concatenate(out, axis=0)[:n]
    
    
def sample_ground_annulus(
    n: int,
    r_inner: float,
    r_outer: float,
    *,
    rng: np.random.Generator,
    outward: str = "down",
    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample uniformly on the annulus in the plane z=0:
        r_inner <= sqrt(x^2+y^2) <= r_outer, z=0

    Returns:
        xyz: (n,3)
        normal: (n,3) constant normals for the plane boundary.

    outward="down" is outward for domain z>=0 (half-dome volume).
    """
    r_inner = float(r_inner)
    r_outer = float(r_outer)
    if not (0.0 <= r_inner < r_outer):
        raise ValueError("Require 0 <= r_inner < r_outer")

    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)

    # Uniform on area of annulus: r^2 uniform
    u = rng.uniform(0.0, 1.0, size=n)
    r = np.sqrt(u * (r_outer**2 - r_inner**2) + r_inner**2)

    x = r * np.cos(theta)
    y = r * np.sin(theta)
    z = np.zeros(n)

    xyz = np.column_stack([x, y, z])

    if outward == "down":
        nvec = np.array([0.0, 0.0, -1.0])
    elif outward == "up":
        nvec = np.array([0.0, 0.0, 1.0])
    else:
        raise ValueError("outward must be 'down' or 'up'")

    normal = np.repeat(nvec[None, :], repeats=n, axis=0)
    return xyz, normal


def sample_hemisphere_surface(
    n: int,
    r: float,
    *,
    rng: np.random.Generator,
    outward: str = "out",   # "out" or "in"
) -> tuple[np.ndarray, np.ndarray]:
    """
    Uniform sampling on the hemisphere surface:
        x^2 + y^2 + z^2 = R^2,  z >= 0

    Returns:
        xyz: (n,3)
        normal: (n,3)  (unit normals)
    """
    r = float(r)
    if r <= 0:
        raise ValueError("R must be > 0")

    # Uniform on sphere surface: phi ~ U[0,2pi), cos(theta) ~ U[-1,1]
    # For hemisphere z>=0 => cos(theta) ~ U[0,1]
    u = rng.uniform(0.0, 1.0, size=n)          # u = cos(theta) in [0,1]
    phi = rng.uniform(0.0, 2.0*np.pi, size=n)

    sin_theta = np.sqrt(1.0 - u*u)
    x = r * sin_theta * np.cos(phi)
    y = r * sin_theta * np.sin(phi)
    z = r * u

    xyz = np.column_stack([x, y, z])

    # Outward normal for interior-of-sphere domain is radial outward: n = xyz / R
    normal = xyz / r
    if outward == "in":
        normal = -normal
    elif outward != "out":
        raise ValueError("outward must be 'out' or 'in'")

    return xyz, normal


def sample_vertical_annulus_volume(
    n: int,
    r_inner: float,
    r_outer: float,
    z_max: float,
    *,
    rng: np.random.Generator,
    z_min: float = 0.0,
    center: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    r_inner = float(r_inner)
    r_outer = float(r_outer)
    z_min = float(z_min)
    z_max = float(z_max)

    if r_inner < 0 or r_outer <= 0:
        raise ValueError("r_inner >= 0 and r_outer > 0 required")
    if r_outer <= r_inner:
        raise ValueError("r_outer must be > r_inner")
    if z_max <= z_min:
        raise ValueError("z_max must be > z_min")

    cx, cy = float(center[0]), float(center[1])

    u = rng.uniform(0.0, 1.0, size=n)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)

    r2 = r_inner**2 + u * (r_outer**2 - r_inner**2)
    rr = np.sqrt(r2)

    x = cx + rr * np.cos(phi)
    y = cy + rr * np.sin(phi)
    z = rng.uniform(z_min, z_max, size=n)

    return np.column_stack([x, y, z])
