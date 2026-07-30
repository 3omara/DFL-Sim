from topology.centralized.settings import *
from networking.address import Address
from topology.remote import Remote

# class representing a remote peer
class CentralizedRemote(Remote):
    def __init__(self, remote_address: Address):
        super().__init__(remote_address)

    def id(self, offset: int = 0) -> int:
        return hash(self.address_) % SIZE

    def notify(self, remote: Remote):
        self.send({
            "method": "notify",
            "ip": remote.address_.ip,
            "port": remote.address_.port
        })