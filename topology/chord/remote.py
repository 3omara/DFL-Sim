import json

from topology.chord.settings import SIZE
from networking.network import *
from topology.remote import Remote
import pickle

# class representing a remote peer
class ChordRemote(Remote):
    def __init__(self, remote_address):
        super().__init__(remote_address)

    def id(self, offset=0) -> int:
        return (self.address_.__hash__() + offset) % SIZE

    def command(self, msg):
        return self.send(msg)

    def get_successors(self) -> list:
        response = pickle.loads(self.send({
            "method": "get_successors"
        }))
        # if our next guy doesn't have successors, return empty list
        if not response["result"]:
            return []
        return response["result"]

    def successor(self) -> Remote:
        response = pickle.loads(self.send({
            "method": "successor"
        }))
        return ChordRemote(response["result"])

    def predecessor(self) -> Remote | None:
        response = pickle.loads(self.send({
            "method": 'predecessor'
        }))
        if not response["result"]:
            return None
        return ChordRemote(response["result"])

    def find_successor(self, id) -> Remote:

        response = pickle.loads(self.send({
            "method": "find_successor", 
            "id": id
        }))
        return ChordRemote(response["result"])

    def closest_preceding_finger(self, id) -> Remote:
        response = json.loads(self.send({
            "method": "closest_preceding_finger",
            "id": id
        }))
        return ChordRemote(response["result"])

    def notify(self, node: Remote):
        self.send({
            "method": "notify",
            "ip": node.address_.ip,
            "port": node.address_.port
        })