import socket
import threading

from networking.network import *
from networking.address import Address
from typing import Any
from abc import ABC, abstractmethod

# decorator to thread-safe Remote's socket
def requires_connection(func):
    """initiates and cleans up connections with remote server"""
    def inner(self, *args, **kwargs):
        with self.mutex_:
            self.open_connection()

            try:
                return func(self, *args, **kwargs)
            finally:
                self.close_connection()
    return inner

# class representing a remote peer
class Remote(ABC):
    def __init__(self, remote_address: Address):
        self.address_ = remote_address
        self.mutex_ = threading.Lock()

    @abstractmethod
    def id(self, offset: int = 0) -> int:
        """Return the logical node id for the current topology."""
        raise NotImplementedError

    def open_connection(self):
        self.socket_ = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket_.connect((self.address_.ip, self.address_.port))

    def close_connection(self):
        self.socket_.close()
        self.socket_ = None

    def __str__(self):
        return f"Remote {self.address_}"

    @requires_connection
    def send(self, msg: Any):
        send_to_socket_bandwidth_limited(self.socket_, msg)
        return read_from_socket(self.socket_)

    def ping(self):
        try:
            self.send({"method": "ping"})
            return True
        except OSError:
            return False

    def push(self, message: dict[str, Any]):
        self.send({"method": "pull", "message": message})