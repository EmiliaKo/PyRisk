
from dataclasses import dataclass



@dataclass
class RiskConfig:
    threshold: float = 0.2
    max_drop: float = 0.05
    steps:int = 5