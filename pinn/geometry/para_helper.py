import numpy as np

def _parallelogram_vertices(width, height, alpha, origin_xy=(0.0, 0.0)):
    """Return 4 vertices (x,y) of the parallelogram in CCW order."""
    width = float(width)
    height = float(height)
    alpha = float(alpha)
    cx, cy = float(origin_xy[0]), float(origin_xy[1])
    shear = np.tan(alpha)

    # bottom edge endpoints
    v0 = np.array([cx - 0.5 * width, cy], dtype=float)
    v1 = np.array([cx + 0.5 * width, cy], dtype=float)
    # top edge endpoints (shifted by shear*height in x, +height in y)
    shift = np.array([height * shear, height], dtype=float)
    v2 = v1 + shift
    v3 = v0 + shift
    return np.stack([v0, v1, v2, v3], axis=0)

def _check_feasible_outside_disk(width, height, alpha, origin_xy, r_inner):
    """If all vertices are within radius r_inner, entire convex polygon is within disk."""
    if r_inner <= 0:
        return
    verts = _parallelogram_vertices(width, height, alpha, origin_xy)
    r2_max = np.max(np.sum(verts**2, axis=1))
    if r2_max <= float(r_inner)**2:
        raise ValueError(
            "No feasible points: the entire parallelogram lies within radius r_inner."
        )


def sample_ground_parallelogram(
    n: int,
    width: float,
    height: float,
    alpha: float,
    *,
    rng: np.random.Generator,
    origin_xy: tuple[float, float] = (0.0, 0.0),
    outward: str = "down",  # "down" or "up"
    r_inner: float = 0.0,   # NEW: exclusion radius
    oversample: float = 3.0,
    max_iters: int = 10_000,
    depot_mode = "dome" 
) -> tuple[np.ndarray, np.ndarray]:
    width = float(width)
    height = float(height)
    alpha = float(alpha)
    r_inner = float(r_inner)

    if width <= 0 or height <= 0:
        raise ValueError("width and height must be > 0")
    if r_inner < 0:
        raise ValueError("r_inner must be >= 0")

    _check_feasible_outside_disk(width, height, alpha, origin_xy, r_inner)

    cx, cy = float(origin_xy[0]), float(origin_xy[1])
    shear = np.tan(alpha)
    r2_inner = r_inner * r_inner

    out_xyz = []
    need = int(n)
    it = 0

    while need > 0:
        it += 1
        if it > max_iters:
            raise RuntimeError(
                "Rejection sampling hit max_iters. "
                "Your r_inner may exclude almost all of the parallelogram."
            )

        m = int(np.ceil(need * oversample))

        # Uniform in parallelogram area (constant Jacobian)
        s = rng.uniform(-0.5 * width, 0.5 * width, size=m)
        t = rng.uniform(0.0, height, size=m)

        x = cx + s + t * shear
        y = cy + t
        z = np.zeros(m, dtype=float)

        xyz = np.column_stack([x, y, z])

        if depot_mode == 'dome':
            if r_inner > 0:
                keep = (x * x + y * y + z * z) > r2_inner
                # keep = (x * x + y * y ) > r2_inner
                xyz = xyz[keep]
            

        if xyz.shape[0] == 0:
            continue

        take = min(need, xyz.shape[0])
        out_xyz.append(xyz[:take])
        need -= take

    xyz = np.concatenate(out_xyz, axis=0)
    
    if outward == "down":
        nvec = np.array([0.0, 0.0, -1.0])
    elif outward == "up":
        nvec = np.array([0.0, 0.0, 1.0])
    else:
        raise ValueError("outward must be 'down' or 'up'")

    normal = np.repeat(nvec[None, :], repeats=n, axis=0)
    return xyz, normal

def sample_parallelogram(
    n: int,
    width: float,
    height: float,
    zmax: float,
    alpha: float,
    *,
    vanish_off = 0,
    rng: np.random.Generator,
    origin_xy: tuple[float, float] = (0.0, 0.0),
    r_inner: float = 0.0,          # interpret as spherical exclusion radius
    oversample: float = 3.0,
    max_iters: int = 10000,
    depot_mode = 'dome',
) -> tuple[np.ndarray, None]:
    zmax = float(zmax)
    if zmax <= 0:
        raise ValueError("zmax must be > 0")

    width = float(width); height = float(height); alpha = float(alpha)
    r_inner = float(r_inner)
    r2_inner = r_inner * r_inner

    cx, cy = float(origin_xy[0]), float(origin_xy[1])
    shear = np.tan(alpha)

    out = []
    need = int(n)
    it = 0

    while need > 0:
        it += 1
        if it > max_iters:
            raise RuntimeError("Rejection sampling hit max_iters in sample_parallelogram.")

        m = int(np.ceil(need * oversample))

        # sample uniformly in parallelogram (xy)
        s = rng.uniform(-0.5 * width, 0.5 * width, size=m)
        t = rng.uniform(0.0 - vanish_off, height + vanish_off, size=m)
        x = cx + s + t * shear
        y = cy + t

        # sample z
        z = rng.uniform(0.0, zmax, size=m)

        xyz = np.column_stack([x, y, z])

        if depot_mode == 'dome':
            if r_inner > 0:
                keep = (x * x + y * y + z * z) > r2_inner   # <-- spherical
                xyz = xyz[keep]
                
        elif depot_mode == 'flat':
            pass
            
        if xyz.shape[0] == 0:
            continue

        take = min(need, xyz.shape[0])
        out.append(xyz[:take])
        need -= take

    xyz = np.concatenate(out, axis=0)

    return xyz, None

def sample_hemisphere_surface(
    n: int,
    r: float,
    *,
    pos_y = True, 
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
    if pos_y:
        y = np.abs(y)
    
    xyz = np.column_stack([x, y, z])

    # Outward normal for interior-of-sphere domain is radial outward: n = xyz / R
    normal = xyz / r
    if outward == "in":
        normal = -normal
    elif outward != "out":
        raise ValueError("outward must be 'out' or 'in'")

    return xyz, normal

def sample_dome(
    n: int, 
    r_inner : float, 
    r_outer : float,
    *, 
    pos_y = True, 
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
    
    xyz = np.concatenate(out, axis=0)[:n]
    if pos_y:
        xyz[:, 1] = np.abs(xyz[:, 1])    
    return xyz
    