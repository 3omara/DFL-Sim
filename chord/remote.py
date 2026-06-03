import json
import socket
import threading

from chord.address import Address
from chord.settings import SIZE
from chord.network import *

# decorator to thread-safe Remote's socket
def requires_connection(func):
    """initiates and cleans up connections with remote server"""
    def inner(self, *args, **kwargs):
        self.mutex_.acquire()

        self.open_connection()
        ret = func(self, *args, **kwargs)
        self.close_connection()
        self.mutex_.release()

        return ret

    return inner


# class representing a remote peer
class Remote:
    def __init__(self, remote_address):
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

    def id(self, offset=0) -> int:
        return (self.address_.__hash__() + offset) % SIZE

    @requires_connection
    def send(self, msg):
        self.socket_.sendall((msg + "\r\n").encode("utf-8"))
        self.last_msg_send_ = msg
        # print "send: %s <%s>" % (msg, self.address_)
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

    def push(self, model): # Push your model and prompt the target to pull
        response = self.send(f"pull {str(model.id_)}")
        return json.loads(response) # Success or Failure

    def pull(self):
        response = self.send('push')
        return json.loads(response) # Model

    def command(self, msg):
        return self.send(msg)

    def get_successors(self):
        response = self.send('get_successors')
        response = json.loads(response)
        # if our next guy doesn't have successors, return empty list
        if response == "":
            return []
        return list(map(
            lambda address: Remote(Address(address["ip"], address["port"])),
            response
        ))

    def successor(self):
        response = json.loads(self.send('get_successor'))
        return Remote(Address(response["ip"], response["port"]))

    def predecessor(self):
        response = self.send('get_predecessor')
        response = json.loads(response)
        if response == "":
            return None
        return Remote(Address(response["ip"], response["port"]))

    def find_successor(self, id):
        response = json.loads(self.send(f'find_successor {id}'))
        return Remote(Address(response["ip"], response["port"]))

    def closest_preceding_finger(self, id):
        response = json.loads(self.send(f'closest_preceding_finger {id}'))
        return Remote(Address(response["ip"], response["port"]))

    def notify(self, node):
        self.send(f'notify {node.address_.ip} {node.address_.port}')