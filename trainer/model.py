from pathlib import Path
import re
import torch

class Model:

    def __init__(self, model_id):
        self.id_ = model_id
        dir_path = "./trainer/models" # Models directory path

        pattern = re.compile(rf"^{re.escape(str(self.id_))}.*")
        for path in Path(dir_path).iterdir():
            if path.is_file() and pattern.match(path.name):
                self.path = Path(dir_path) / path.name
                self.size = path.stat().st_size
                break

    def __str__(self):
        return f"ID: {str(self.id_)}, Path: {self.path}, Size: {self.size}"
    