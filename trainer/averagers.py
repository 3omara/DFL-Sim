from trainer.model import Model
from typing import Iterable, Dict
import torch

def fedavg(state_dicts: Iterable[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if len(state_dicts) == 0:
        return
    avg_state = state_dicts[0]
    n = len(state_dicts) - 1
    for k in avg_state:
            avg_state[k] /= n
    for idx in range(2, len(state_dicts)):
        model_state = state_dicts[idx]
        for k in avg_state:
            avg_state[k] += model_state[k]/n

    return avg_state