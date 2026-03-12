import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PINN(nn.Module):
    def __init__(
        self,
        in_dim: int, 
        out_dim: int, 
        *, 
        width: int = 128, 
        depth: int = 4, 
        activation: str = 'tanh',
        fourier_dim: int = 64, 
        fourier_sigma: float = 1.0, 
        output_transform=None, 
        device=None,
        Lx=1, 
        Ly=1, 
        Lz=1
        ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.depth = depth
        self.output_transform = output_transform
        
        self.Lx = Lx
        self.Ly = Ly
        self.Lz = Lz
        
        act = activation.lower()
        self.act_name = act
        self.act = nn.Tanh() if act == "tanh" else nn.SiLU() if act in ("silu", "swish") else nn.ReLU()
        
        # Fourier features
        self.fourier_dim = int(fourier_dim)
        if self.fourier_dim > 0:
            B = torch.normal(mean=0.0, std=fourier_sigma, size=(self.fourier_dim, in_dim))
            self.register_buffer("B", B)
            feat_dim = 2 * self.fourier_dim
        else:
            feat_dim = in_dim
            
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(feat_dim, width))
        for _ in range(depth - 2):
            self.layers.append(nn.Linear(width, width))
        self.layers.append(nn.Linear(width, out_dim))

        self._init_weights()

        if device is not None:
            self.to(device)
            
    def _init_weights(self):
        # Xavier with activation gain for hidden, gain=1 for head
        gain = nn.init.calculate_gain("tanh") if self.act_name == "tanh" else nn.init.calculate_gain("relu")
        for i, layer in enumerate(self.layers):
            if not isinstance(layer, nn.Linear):
                continue
            g = gain if i < len(self.layers) - 1 else 1.0
            nn.init.xavier_uniform_(layer.weight, gain=g)
            nn.init.zeros_(layer.bias)
        
        # final = self.layers[-1]
        # rho_idx = 1
        # rho0 = 1e-4  # desired initial sigmoid output
        # rho0 = min(max(rho0, 1e-6), 1 - 1e-6)
        # final.bias.data[rho_idx] = math.log(rho0 / (1.0 - rho0))

        # # optional: damp rho head weights so it stays small early
        # final.weight.data[rho_idx].mul_(0.1)
        
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.fourier_dim <= 0:
            return x
        proj = 2.0 * math.pi * (x @ self.B.t())
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=1)
    
    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        xn = torch.empty_like(x)
        xn[:, 0] = 2 * x[:, 0] / (self.Lx + 1e-12) + 1        # [-W,0] -> [-1,1]
        xn[:, 1] = 2.0 * x[:, 1] / (self.Ly + 1e-12) - 1.0    # [0,H] -> [-1,1]
        xn[:, 2] = 2.0 * x[:, 2] / (self.Lz + 1e-12) - 1.0    # [0,zmax] -> [-1,1]
        return xn
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self._normalize(x)
        z = self._encode(xn)
        h = z
        for layer in self.layers[:-1]:
            h = self.act(layer(h))
        y = self.layers[-1](h)

        if self.output_transform is not None:
            y = self.output_transform(x, y)
            # print(y[:, 1].mean())
        return y