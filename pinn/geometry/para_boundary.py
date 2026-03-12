import numpy as np
from pinn.sampling.base import Sample
from pinn.geometry.para_helper import sample_ground_parallelogram, sample_hemisphere_surface, sample_parallelogram, sample_dome
 
class ParallelCustomerSampler:
    def __init__(self, config, *, outward : str = "up", weight : float = 1.0):
        self.width = config['para_width']
        self.cus_width = config['cus_width']
        self.height = config['para_height']
        self.zmax = config['para_zmax']
        self.alpha = config['alpha']
        self.r_inner = config['r_inner']
        self.outward = outward
        self.depot_mode = config['depot_mode']
        
    def sample(self, n, *, seed: int | None = None) -> Sample: 
        rng = np.random.default_rng(seed)
        x, normal = sample_ground_parallelogram(
            n, 
            self.cus_width * 2,
            self.height,
            self.alpha,
            rng=rng, 
            r_inner=self.r_inner,
            depot_mode=self.depot_mode
        )
        # x = x[x[:, 0] <= 0]
        area = self.width * self.height - np.pi*self.r_inner**2
        return Sample(
            x=x, 
            meta= {
                "region": "boundary", 
                "patch": "para_cust",
                "normal": normal, 
                "outward" : self.outward, 
                "area": area, 
                "width": self.width,
                "height": self.height,
                "z_max": self.zmax,
                "alpha": self.alpha,
            },
        )
        
    def get_tag(self):
        tag = f'ParallelCustomerSampler: r_inner={self.r_inner}, w={self.width}, h={self.height}'
        return tag
        
class ParallelDepotSampler:
    def __init__(self, config, *, outward : str = "down", weight : float = 1.0):
        self.r_inner = config['r_inner']
        self.outward = outward
        self.depot_mode = config['depot_mode']

    def sample(self, n, *, seed: int | None = None) -> Sample: 
        rng = np.random.default_rng(seed)
        if self.depot_mode == 'dome':
            x, normal = sample_hemisphere_surface(
                n, 
                self.r_inner,
                rng=rng,
            )
        else:
            x = np.random.random(size=n) * self.r_inner - self.r_inner/2
            y = np.zeros_like(x)
            z = np.random.random(size=n) * self.r_inner
            x = np.stack((x, y, z), axis=0).T
            normal = np.zeros_like(x)
            normal[:, 1] = 1
            
        # x = -np.random.random(n)*self.r_inner
        # y = np.random.random(n)*self.r_inner
        # z = np.zeros_like(x)
        # x = np.stack((x, y, z))
        
        # x = x[x[:, 0] <= 0]
        # x = sample_dome(n, self.r_inner, self.r_inner*2, rng=rng)
        # norm = np.linalg.norm(x, axis=1, keepdims=True)
        # norm = np.maximum(norm, 1e-8)
        # normal =  - x / norm 
        area = np.pi*self.r_inner**2
        return Sample(
            x=x, 
            meta= {
                "region": "boundary", 
                "patch": "para_depot",
                "normal": normal, 
                "outward" : self.outward, 
                "area": area, 
            },
        )
                
    def get_tag(self):
        tag = f'ParallelDepotSampler: r_inner={self.r_inner}'
        return tag
        
        
class ParallelVanishSampler:
    def __init__(self, config, *, outward: str = "out", weight: float = 1.0):
        self.width = float(config["para_width"])
        self.cus_width = float(config["cus_width"])
        self.height = float(config["para_height"])
        self.zmax = float(config["para_zmax"])
        self.r_inner = float(config.get("r_inner", 0.0))
        self.vanish_off = float(config.get("vanish_off", 0.0))

        self.origin_xy = tuple(config.get("para_origin_xy", (0.0, 0.0)))
        self.cx, self.cy = float(self.origin_xy[0]), float(self.origin_xy[1])

        self.outward = outward
        self.weight = float(weight)
        self.depot_mode = config["depot_mode"]

        if self.width <= 0 or self.height <= 0 or self.zmax <= 0:
            raise ValueError("para_width, para_height, para_zmax must be > 0")
        if self.cus_width < 0:
            raise ValueError("cus_width must be >= 0")
        if self.cus_width > 0.5 * self.width:
            raise ValueError(
                f"cus_width must satisfy cus_width <= width/2. "
                f"Got cus_width={self.cus_width}, width/2={0.5*self.width}."
            )
        if self.vanish_off < 0:
            raise ValueError("vanish_off must be >= 0")

        # x-range of full prism
        self.x_min = self.cx - 0.5 * self.width
        self.x_max = self.cx + 0.5 * self.width

        # original customer rectangle on bottom plane
        self.x_cus_min = self.cx - self.cus_width
        self.x_cus_max = self.cx + self.cus_width
        self.y_cus_min = self.cy
        self.y_cus_max = self.cy + self.height

        # enlarged vanish box in y-direction
        self.y_min = self.cy - self.vanish_off
        self.y_max = self.cy + self.height + self.vanish_off
        self.vanish_height = self.y_max - self.y_min

        if self.x_max <= self.x_min:
            raise ValueError("Invalid x-range.")
        if self.y_max <= self.y_min:
            raise ValueError("Invalid y-range after vanish_off enlargement.")

        # bottom vanish area = enlarged rectangle minus customer rectangle
        bottom_total_area = self.width * self.vanish_height
        customer_area = (2.0 * self.cus_width) * self.height
        self.bottom_vanish_area = bottom_total_area - customer_area

        if self.bottom_vanish_area <= 0:
            raise ValueError(
                "Bottom vanish face has zero or negative area after removing customer rectangle. "
                f"width={self.width}, vanish_height={self.vanish_height}, "
                f"cus_width={self.cus_width}, height={self.height}"
            )

        # We sample bottom by splitting into 4 rectangles around the customer rectangle:
        #   left   : [x_min, x_cus_min] x [y_min, y_max]
        #   right  : [x_cus_max, x_max] x [y_min, y_max]
        #   lower  : [x_cus_min, x_cus_max] x [y_min, y_cus_min]
        #   upper  : [x_cus_min, x_cus_max] x [y_cus_max, y_max]
        self.bottom_parts = []

        left_w = max(0.0, self.x_cus_min - self.x_min)
        if left_w > 0:
            self.bottom_parts.append(
                ("left", self.x_min, self.x_cus_min, self.y_min, self.y_max, left_w * self.vanish_height)
            )

        right_w = max(0.0, self.x_max - self.x_cus_max)
        if right_w > 0:
            self.bottom_parts.append(
                ("right", self.x_cus_max, self.x_max, self.y_min, self.y_max, right_w * self.vanish_height)
            )

        lower_h = max(0.0, self.y_cus_min - self.y_min)
        cus_w = max(0.0, self.x_cus_max - self.x_cus_min)
        if cus_w > 0 and lower_h > 0:
            self.bottom_parts.append(
                ("lower", self.x_cus_min, self.x_cus_max, self.y_min, self.y_cus_min, cus_w * lower_h)
            )

        upper_h = max(0.0, self.y_max - self.y_cus_max)
        if cus_w > 0 and upper_h > 0:
            self.bottom_parts.append(
                ("upper", self.x_cus_min, self.x_cus_max, self.y_cus_max, self.y_max, cus_w * upper_h)
            )

        if len(self.bottom_parts) == 0:
            raise ValueError("No valid bottom vanish sub-rectangles found.")

        self.faces = ["bottom", "top", "xMin", "xMax", "yMin", "yMax"]

    def _keep_outside_sphere_mask(self, xyz: np.ndarray) -> np.ndarray:
        if self.r_inner <= 0:
            return np.ones((xyz.shape[0],), dtype=bool)
        r2 = self.r_inner * self.r_inner
        return (xyz[:, 0] ** 2 + xyz[:, 1] ** 2 + xyz[:, 2] ** 2) > r2

    def _keep_outside_square_mask(self, xyz: np.ndarray) -> np.ndarray:
        if self.r_inner <= 0:
            return np.ones((xyz.shape[0],), dtype=bool)
        return ~((np.abs(xyz[:, 0]) < self.r_inner / 2) & (xyz[:, 2] < self.r_inner))

    def _sample_bottom_vanish_xy(self, m: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        m = int(m)
        areas = np.array([p[5] for p in self.bottom_parts], dtype=float)
        probs = areas / np.sum(areas)

        choice = rng.choice(len(self.bottom_parts), size=m, p=probs)

        x = np.empty(m, dtype=float)
        y = np.empty(m, dtype=float)

        for i, (_, xa, xb, ya, yb, _) in enumerate(self.bottom_parts):
            mask = (choice == i)
            k = int(np.sum(mask))
            if k == 0:
                continue
            x[mask] = rng.uniform(xa, xb, size=k)
            y[mask] = rng.uniform(ya, yb, size=k)

        return x, y

    def _sample_face_raw(
        self, fname: str, m: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample m points uniformly on a face (WITHOUT depot rejection).
        Returns xyz (m,3), nrm (m,3).
        """
        m = int(m)
        xyz = np.zeros((m, 3), dtype=float)
        nrm = np.zeros((m, 3), dtype=float)

        u1 = rng.uniform(0.0, 1.0, size=m)
        u2 = rng.uniform(0.0, 1.0, size=m)

        if fname == "top":
            x = self.x_min + u1 * (self.x_max - self.x_min)
            y = self.y_min + u2 * (self.y_max - self.y_min)
            xyz[:, 0] = x
            xyz[:, 1] = y
            xyz[:, 2] = self.zmax
            nrm[:] = np.array([0.0, 0.0, 1.0])

        elif fname == "bottom":
            x, y = self._sample_bottom_vanish_xy(m, rng)
            xyz[:, 0] = x
            xyz[:, 1] = y
            xyz[:, 2] = 0.0
            nrm[:] = np.array([0.0, 0.0, -1.0])

        elif fname == "xMin":
            y = self.y_min + u1 * (self.y_max - self.y_min)
            z = u2 * self.zmax
            xyz[:, 0] = self.x_min
            xyz[:, 1] = y
            xyz[:, 2] = z
            nrm[:] = np.array([-1.0, 0.0, 0.0])

        elif fname == "xMax":
            y = self.y_min + u1 * (self.y_max - self.y_min)
            z = u2 * self.zmax
            xyz[:, 0] = self.x_max
            xyz[:, 1] = y
            xyz[:, 2] = z
            nrm[:] = np.array([1.0, 0.0, 0.0])

        elif fname == "yMin":
            x = self.x_min + u1 * (self.x_max - self.x_min)
            z = u2 * self.zmax
            xyz[:, 0] = x
            xyz[:, 1] = self.y_min
            xyz[:, 2] = z
            nrm[:] = np.array([0.0, -1.0, 0.0])

        elif fname == "yMax":
            x = self.x_min + u1 * (self.x_max - self.x_min)
            z = u2 * self.zmax
            xyz[:, 0] = x
            xyz[:, 1] = self.y_max
            xyz[:, 2] = z
            nrm[:] = np.array([0.0, 1.0, 0.0])

        else:
            raise ValueError(f"Unknown face: {fname}")

        return xyz, nrm

    def _collect_n_kept_on_face(
        self,
        fname: str,
        n_face: int,
        rng: np.random.Generator,
        *,
        oversample_factor: float = 2.0,
        max_iters: int = 50_000,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        Keep sampling until we have exactly n_face accepted points on this face.
        """
        got = 0
        out_xyz = []
        out_nrm = []
        stats = {"tried": 0, "kept": 0, "target": int(n_face)}

        it = 0
        while got < n_face:
            it += 1
            if it > max_iters:
                raise RuntimeError(
                    f"ParallelVanishSampler: face '{fname}' hit max_iters "
                    f"(likely depot rejection too heavy; r_inner={self.r_inner})."
                )

            need = n_face - got
            m = int(np.ceil(need * oversample_factor))

            xyz, nrm = self._sample_face_raw(fname, m, rng)
            stats["tried"] += int(xyz.shape[0])

            if self.depot_mode == "dome":
                keep = self._keep_outside_sphere_mask(xyz)
            else:
                keep = self._keep_outside_square_mask(xyz)

            xyz = xyz[keep]
            nrm = nrm[keep]
            stats["kept"] += int(xyz.shape[0])

            if xyz.shape[0] == 0:
                continue

            take = min(need, xyz.shape[0])
            out_xyz.append(xyz[:take])
            out_nrm.append(nrm[:take])
            got += take

        return np.concatenate(out_xyz, axis=0), np.concatenate(out_nrm, axis=0), stats

    def sample(self, n: int, *, seed: int | None = None) -> Sample:
        rng = np.random.default_rng(seed)
        n = int(n)

        out_xyz = []
        out_nrm = []
        stats = {}

        for fname in self.faces:
            xyz_f, nrm_f, st = self._collect_n_kept_on_face(fname, n, rng)
            out_xyz.append(xyz_f)
            out_nrm.append(nrm_f)
            stats[fname] = st

        x = np.concatenate(out_xyz, axis=0)
        normal = np.concatenate(out_nrm, axis=0)

        # total vanish boundary area
        A_bottom = self.bottom_vanish_area
        A_top = self.width * self.vanish_height
        A_xMin = self.vanish_height * self.zmax
        A_xMax = self.vanish_height * self.zmax
        A_yMin = self.width * self.zmax
        A_yMax = self.width * self.zmax
        area_total = float(A_bottom + A_top + A_xMin + A_xMax + A_yMin + A_yMax)

        return Sample(
            x=x,
            meta={
                "region": "boundary",
                "patch": "para_vanish",
                "normal": normal,
                "outward": self.outward,
                "area": area_total,
                "faces": self.faces,
                "n_per_face": n,
                "width": self.width,
                "cus_width": self.cus_width,
                "height": self.height,
                "vanish_off": self.vanish_off,
                "vanish_height": self.vanish_height,
                "z_max": self.zmax,
                "r_inner": self.r_inner,
                "origin_xy": (self.cx, self.cy),
                "x_range": (self.x_min, self.x_max),
                "y_range": (self.y_min, self.y_max),
                "customer_x_range": (self.x_cus_min, self.x_cus_max),
                "customer_y_range": (self.y_cus_min, self.y_cus_max),
                "bottom_parts": [
                    {
                        "name": name,
                        "x_range": (xa, xb),
                        "y_range": (ya, yb),
                        "area": a,
                    }
                    for (name, xa, xb, ya, yb, a) in self.bottom_parts
                ],
                "face_accept_stats": stats,
            },
        )

    def get_tag(self):
        return (
            f"ParallelVanishSampler(6 faces, enlarged y): "
            f"W={self.width}, cusW={self.cus_width}, H={self.height}, "
            f"off={self.vanish_off}, zmax={self.zmax}, r_inner={self.r_inner}"
        )