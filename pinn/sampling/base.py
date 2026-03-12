from dataclasses import dataclass
from typing import Protocol, Dict, Any
import numpy as np

@dataclass(frozen=True)
class Sample:
    x: np.ndarray
    meta: Dict[str, Any]
    
class PointSampler(Protocol):
    def sample(self, n: int, *, seed: int | None = None) -> Sample:
        ...
        
    def get_tag(self) -> str:
        ...