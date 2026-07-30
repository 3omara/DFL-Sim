from abc import ABC, abstractmethod
from globals import StateDict
from topology.node import Node

class Mixer(ABC):
    def __init__(self, _node: Node):
        self._node = _node

    def __getattribute__(self, name):
        if name in {"_node", "__class__", "__dict__", "__getattribute__"}:
            return object.__getattribute__(self, name)

        try:
            attr = object.__getattribute__(self, name)
        except AttributeError:
            node = object.__getattribute__(self, "_node")
            attr = getattr(node, name)

        if callable(attr):
            def wrapper(*args, **kwargs):
                print(f"Calling {name}")
                return attr(*args, **kwargs)
            return wrapper

        return attr

    @abstractmethod
    def run(self):
        pass