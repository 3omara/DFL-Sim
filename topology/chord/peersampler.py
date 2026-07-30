from topology.chord.chord import Local
import random
from topology.chord.settings import SIZE

class PeerSampler(Local):
    def __init__(self, local_address, bandwidth, remote_address = None, model = None):
        super().__init__(local_address, bandwidth, remote_address, model)
    
    def model_exchange(self):
        super().model_exchange()
        sampled_id = random.randrange(SIZE)
        remote = self.find_successor(sampled_id)
        status = remote.push(self.model)
        # self.log(f"Sending {self.model} to {remote.address}: {status}")