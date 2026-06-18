from pathlib import Path
import re
import torch

class Model:

    def __init__(self, id_, path, size):
        self.id_ = id_
        self.path = path
        self.size = size

    @classmethod
    def from_disk(cls, id_, dir_path="./trainer/models"):
        pattern = re.compile(rf"^{re.escape(str(id_))}(?:[_.\-]|$)")
        for path in Path(dir_path).iterdir():
            if path.is_file() and pattern.match(path.name):
                return cls(
                    id_=id_,
                    path=path,
                    size=path.stat().st_size
                )
        return None

    def __str__(self):
        return f"ID: {str(self.id_)}, Path: {self.path}, Size: {self.size}"

    def __eq__(self, other):
        return self.id_ == other.id_

    def load_state_dict(self):
        return torch.load(self.path)

    def save_state_dict(self, state_dict):
        torch.save(state_dict, self.path)
    