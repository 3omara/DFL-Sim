from pathlib import Path
import re
import torch
import time
import threading
from decorators import repeat_and_sleep
from globals import *

class ModelNotFoundError(Exception):
    pass
    
class Model:
    _max_model_per_node = 5
    _registry: dict[int, dict[float, Path]] = {} 
    _mutex = threading.Lock()
    dir_path= Path("./trainer/models")
    
    def __init__(self, 
                 id_:int, 
                 timestamp:float, 
                 path:Path, 
                 size:int):
        self.id_ = id_
        self.timestamp = timestamp
        self.size = size
        self.set_path(path)
        
    def set_path(self, path: Path):
        self.path = path
        to_delete = None
        with self._mutex:
            self._registry.setdefault(self.id_, {})[self.timestamp] = path
            if len(self._registry[self.id_]) > self._max_model_per_node:
                oldest = min(self._registry[self.id_])
                to_delete = self._registry[self.id_].pop(oldest)
        if to_delete:
            to_delete.unlink(missing_ok=True)
    
    @classmethod
    def from_disk(cls, id_: int, timestamp: float):
        pattern = re.compile(rf"^{re.escape(str(id_)+"_"+str(timestamp))}\.pth")
        for path in cls.dir_path.iterdir():
            if path.is_file() and pattern.match(path.name):
                return cls(
                    id_=id_,
                    timestamp = timestamp,
                    path=path,
                    size=path.stat().st_size
                )
        raise ModelNotFoundError(f"Model {id_} with timestamp {timestamp} not found in {cls.dir_path.name}")

    def __str__(self):
        return f"ID: {str(self.id_)}, Timestamp: {str(self.timestamp)}, Path: {self.path}, Size: {self.size}"

    def __eq__(self, other):
        return isinstance(other, Model) and self.id_ == other.id_ and self.timestamp == other.timestamp
    
    def __hash__(self):
        return hash((self.id_, self.timestamp))

    def load_state_dict(self) -> StateDict:
        return torch.load(self.path)

    @classmethod
    def save_state_dict(self, id_: int, state_dict: StateDict) -> "Model":
        new_timestamp = time.time()
        new_path = self.dir_path / f"{id_}_{new_timestamp}.pth"
        torch.save(state_dict, new_path)
        new_size = new_path.stat().st_size
        return Model(id_=id_,
                     timestamp=new_timestamp,
                     path=new_path,
                     size=new_size,)
    