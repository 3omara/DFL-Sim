from mixer import Mixer
from topology.node import Node
from config import NUM_LOCAL_STEPS
from trainer.model import Model
from globals import StateDict

class ParameterServer(Mixer):
    def __init__(self, _node: Node, is_server: bool = False):
        super().__init__(_node)
        self.is_server = is_server
        self.round = 0

    def run(self):
        if self.is_server:
            self.run_server()
        else:
            self.run_client()

    def run_client(self):
        global_model = self._node.wait_for_messages(1)[0]["gradient"]

        local_update = self.trainer.train_local_steps(
            state_dict=global_model,
            num_steps=NUM_LOCAL_STEPS)
        
        self.model = Model.save_state_dict(self._node.id(), local_update)
        msg = {
            "gradient": local_update
        }
        self._node.push(msg)

    def run_server(self):
        msg = {
            "gradient": self._node.model.load_state_dict()
        }
        self.push(msg)
        local_updates = self._node.wait_for_messages(
            len(self._node.neighbors),
            predicate=lambda _: len(self._node.neighbors) > 0
        )

        state_dicts: list[StateDict] = [m["gradient"] for m in local_updates]
        avg_model = state_dicts[0]
        for sd in state_dicts[1:]:
            for k in avg_model:
                avg_model[k] += sd[k]

        n = len(state_dicts)
        for k in avg_model:
            avg_model[k] /= n

        ### Benchmarking ###
        if (self.round + 1) % 100 == 0:
            avg_loss, accuracy = self._node.tester.evaluate(avg_model)
            print(f"Round: {self.round + 1}, Average Loss: {avg_loss}, Accuracy: {accuracy}")
        self.round += 1
        ### Benchmarking ###
