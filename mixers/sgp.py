from mixer import Mixer
from topology.node import Node
from globals import StateDict
from config import NUM_LOCAL_STEPS, LEARNING_RATE
from trainer.model import Model

class SGP(Mixer):
    def __init__(
            self,
            _node: Node,
            step_size: float,
            out_neighbors: int
        ):
        super().__init__(_node)
        """
        step_size refers to the inverse of the mixing weight.
        step_size should be (number of neighbors + 1) according to the paper.
        """
        self.step_size = step_size 
        self._w = 1
        self._x: StateDict = _node.model.load_state_dict()
        self.out_neighbors = out_neighbors

    def run(self):
        local_update = self.trainer.train_local_steps(
			state_dict=self._node.model.load_state_dict(),
			num_steps=NUM_LOCAL_STEPS)
        self._x = {k: 1/self.step_size * (self._x[k] - LEARNING_RATE * local_update[k]) for k in self._x} # x^(k+(1/2)).
        self._w = 1/self.step_size * self._w # w^(k+(1/2)).
        msg = { # Possible sim optimization: save it on disk to free memory.
            "gradient": self._x,
            "pushsumweight": self._w
        }
        self._node.push(msg)
        updates = self._node.wait_for_messages(self.out_neighbors)
        for update in updates:
            for k in self._x:
                self._x[k] += update["gradient"]
            self._w += update["pushsumweight"]

        self._node.model = Model.save_state_dict(
            self._node.id(),  
            {k: v/self._w for k,v in self._x.items()})
