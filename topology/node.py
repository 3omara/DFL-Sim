import socket
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Optional
import numpy as np
import time

from helpers import Daemon
from networking.address import Address
from networking.network import send_to_socket
from trainer.model import Model
from trainer.trainer import Trainer
from topology.remote import Remote

class Node(ABC):
    def __init__(
        self,
        address: Address,
        # bandwidth: float,
        model: Optional[Model] = None,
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
        try:
            wakeup = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            wakeup.connect((self.address_.ip, int(self.address_.port)))
            send_to_socket(wakeup, {"method": "shutdown"})
            wakeup.close()
        except OSError:
            pass


def randomly_init_topology(
        num_nodes: int,
        client_cls: type[Node],
        address_cls: type[Address],
        rng: np.random.Generator,
        client_kwargs: list[dict[str, Any]],
    ) -> list:
    # create addresses
    address_list = map(lambda addr: address_cls('127.0.0.1', addr), list(set(map(lambda x: rng.integers(40000,50000), range(num_nodes)))))
    # keep unique ones
    address_list = sorted(set(address_list))
    # create the nodes
    locals_list   = []
    for i, address in enumerate(address_list[:]):
        try:
            local = client_cls(
                address=address,
                **client_kwargs[i]
            )
            if len(locals_list) > 0:
                # use a random already created peer's address
                # as a remote
                local.join(locals_list[rng.integers(len(locals_list))].address_)
            else:
                local.join()

        except socket.error: # socket busy
            address_list.remove(address)
            continue
        local.start()
        locals_list.append(local)
        time.sleep(0.1)
    
    return locals_list