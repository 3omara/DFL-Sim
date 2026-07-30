import socket
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Optional

from helpers import Daemon
from networking.address import Address
from trainer.model import Model
from trainer.trainer import Trainer
from topology.remote import Remote

class Node(ABC):
    def __init__(
        self,
        address: Address,
        # bandwidth: float,
        model: Optional[Model],
        trainer_kwargs: Optional[dict[str, Any]] = None,
    ):
        self.address_ = address
        # self.bandwidth = bandwidth # bps
        self.model = model
        self.trainer = Trainer(**trainer_kwargs)
        self.receive_buffer: set[dict[str, Any]] = set()
        self.shutdown_ = False
        self.daemons_: dict[str, Daemon] = {}
        self.neighbors: set[Remote] = set()
        self.pull_event = threading.Condition() # Notifies on every successful message pull
        self.push_event = threading.Condition() # Notifies on every successful message push
        # self.train_event = threading.Condition()
        self.socket_ = None

    @property
    @abstractmethod
    def daemon_methods(self) -> list[str]:
        """Return the topology-specific methods that should run as daemons."""
        raise NotImplementedError

    @abstractmethod
    def id(self, offset: int = 0) -> int:
        """Return the logical node id for the current topology."""
        raise NotImplementedError

    @abstractmethod
    def join(self, *args, **kwargs) -> None:
        """Join the network or bootstrap the topology."""
        raise NotImplementedError

    @abstractmethod
    def run(self) -> None:
        """Main network loop for this topology."""
        raise NotImplementedError

    def start(self) -> None:
        for method_name in self.daemon_methods:
            if hasattr(self, method_name):
                self.daemons_[method_name] = Daemon(self, method_name)
                self.daemons_[method_name].start()

    def wait_for_messages(
        self,
        count: int,
        predicate: Callable[[Any,], bool] = lambda _: True,
        timeout: float | None = 10
    ):
        with self.pull_event:
            self.pull_event.wait_for(
                predicate=lambda: sum(predicate(m) for m in self.receive_buffer) >= count,
                timeout = timeout
            )

            matches = [m for m in self.receive_buffer if predicate(m)]
            matches = matches[:count]
            for m in matches:
                self.receive_buffer.remove(m)
            return matches

    def push(self, message: dict[str, Any]) -> None:
        for neighbor in self.neighbors:
            try:
                neighbor.push(message)
                with self.push_event:
                    self.push_event.notify_all()        
            except OSError:
                pass
    
    def pull(self, message: dict[str, Any]):
        with self.pull_event:
            self.receive_buffer.put(message)
            self.pull_event.notify_all()

    def ping(self) -> bool:
        return True
    
    def shutdown(self) -> None:
        self.shutdown_ = True
        if self.socket_ is not None:
            try:
                self.socket_.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.socket_.close()
            except OSError:
                pass
