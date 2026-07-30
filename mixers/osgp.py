from mixer import Mixer
from topology.node import Node
from globals import StateDict
from config import NUM_LOCAL_STEPS, LEARNING_RATE
from trainer.model import Model
import threading

class OverlapStochasticGradientPush(Mixer):
    def __init__(
            self,
            _node: Node,
            step_size: float,
            out_neighbors: int,
            in_neighbors: int, # Expected.
            delay: int
        ):
        super().__init__(_node)
        """
            step_size refers to the inverse of the mixing weight.
            step_size should be (number of neighbors + 1) according to the paper.
        """
        self.step_size = step_size 
        self.delay = delay # Taw
        self._w = 1
        self._x: StateDict = _node.model.load_state_dict()
        self._count_since_last = 0
        self._round = 0
        self.out_neighbors = out_neighbors
        self.in_neighbors = in_neighbors # This method requires knowing our in_neighbors in advance??

    def run(self):
        local_update = self.trainer.train_local_steps(
			state_dict=self._node.model.load_state_dict(),
			num_steps=NUM_LOCAL_STEPS)
        self._x = {k: (self._x[k] - LEARNING_RATE * local_update[k]) for k in self._x} # x^(k+(1/2)).
        msg = { # Possible sim optimization: save it on disk to free memory.
            "gradient": {k: 1/self.step_size * v for k, v in self._x.items()},
            "pushsumweight": 1/self.step_size * self._w,
            "round": self._round
        }
        if self._round % self.delay == 0:
            async_send = threading.Thread(
                target=self._node.push,
                args=(msg,),
                daemon=True
            )
            async_send.start()
            self._x = {k: 1/self.step_size * v for k, v in self._x.items()}
            self._w = 1/self.step_size * self._w
            self._received = 0

        updates = []
        if self._count_since_last == self.delay:
            updates = self._node.wait_for_messages(
                self.in_neighbors - self._received, 
                predicate= lambda msg: msg["round"] == self._round - self.delay, 
                timeout=120)
            self._count_since_last = 0
            if len(updates) < (self.in_neighbors - self._received): # Should I calculate an appropriate timeout??
                raise Exception("Neighbor messages not received during set timeout")
        else:
            self._count_since_last += 1

        updates.extend(self._node.wait_for_messages(self.out_neighbors, timeout=0))
        for update in updates:
            for k in self._x:
                self._x[k] += update["gradient"][k]
            self._w += update["pushsumweight"]
            self._received += 1

        self._node.model = Model.save_state_dict(
            self._node.id(),  
            {k: v/self._w for k,v in self._x.items()})
        self._round += 1
