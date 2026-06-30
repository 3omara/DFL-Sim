import json
import socket
import threading

from networking.network import *
from networking.address import Address
from trainer.model import Model

# decorator to thread-safe Remote's socket
def requires_connection(func):
    """initiates and cleans up connections with remote server"""
    def inner(self, *args, **kwargs):
        with self.mutex_:
            self.open_connection()
            try:
                ret = func(self, *args, **kwargs)
            finally:
                self.close_connection()
        return ret

    return inner


# class representing a remote peer
class Remote:
    def __init__(self, remote_address: Address):
        self.address_ = remote_address
        self.mutex_ = threading.Lock()

    def open_connection(self):
        self.socket_ = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket_.connect((self.address_.ip, self.address_.port))

    def close_connection(self):
        self.socket_.close()
        self.socket_ = None

    def __str__(self):
        return f"Remote {self.address_}"

    @requires_connection
    def send(self, msg: str):
        self.socket_.sendall((msg + "\r\n").encode("utf-8"))
        self.last_msg_send_ = msg
        return read_from_socket(self.socket_)

    def ping(self):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.connect((self.address_.ip, self.address_.port))
            s.sendall(("\r\n").encode("utf-8"))
            s.close()
            return True
        except socket.error:
            return False

    def push(self, model:Model): # Push your model and prompt the target to pull
        self.send(f"pull {str(model.id_)} {str(model.timestamp)}")
        # return json.loads(response) # Success or Failure

    def pull(self):
        response = self.send('push')
        return json.loads(response) # Model

    def command(self, msg: str):
        return self.send(msg)

    def notify(self, node:"Remote"):
        self.send(f'notify {node.address_.ip} {node.address_.port}')