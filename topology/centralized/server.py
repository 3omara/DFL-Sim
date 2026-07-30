from networking.address import Address
from trainer.model import Model
from topology.centralized.remote import Remote
import socket
from networking.network import *
from decorators import repeat_and_sleep
from globals import STABILIZE_INT
from trainer.trainer import Tester
from topology.centralized.settings import *
from topology.node import Node

class Server(Node):
    def __init__(self, 
                 address: Address, 
                 model:Model, 
                 tester_kwargs: dict[str, any]):
        super().__init__(address, model, None)
        self.tester = Tester(**tester_kwargs)

    @property
    def daemon_methods(self):
        return ["run", "train", "stabilize"]
    
    def id(self):
        return hash(self.address_) % SIZE

    def notify(self, remote: Remote):
        self.neighbors.add(remote)

    def join(self):
        return

    # @repeat_until_shutdown
    # def train(self) -> bool:
    #     with self.is_model_received:
    #         self.is_model_received.wait_for(
    #             lambda: len(self.clients) > 0 and (len(self.buffer) >= len(self.clients))
    #             )
    #         buffer_copy = self.buffer.copy()
    #         self.buffer.clear()

    #     state_dicts = [m.load_state_dict() for m in buffer_copy]
    #     avg_model = fedavg(state_dicts)

    #     self.model = Model.save_state_dict(self.id_(), avg_model)
    #     self.push()
    #     if (self.round + 1) % 100 == 0:
    #         avg_loss, accuracy = self.tester.evaluate(avg_model)
    #         print(f"Round: {self.round + 1}, Average Loss: {avg_loss}, Accuracy: {accuracy}")
    #     self.round += 1
    #     return True

    @repeat_and_sleep(STABILIZE_INT)
    def stabilize(self):
        if self.neighbors is None:
            return
        
        for client in self.neighbors.copy():
            if not client.ping():
                self.neighbors.remove(client)
    
    def run(self):
        self.socket_ = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket_.bind((self.address_.ip, int(self.address_.port)))
        self.socket_.listen(10)

        while 1:
            try:
                conn, addr = self.socket_.accept()
            except socket.error:
                self.shutdown_ = True
                break

            request = read_from_socket(conn)
            data = pickle.loads(request)
            command = data["method"]
            response = {"ok": True, "result": None}

            try:
                if command == 'notify':
                    client = Address(data["ip"], data["port"])
                    self.notify(Remote(client))
                if command == 'pull':
                    self.pull(data["message"])
            except Exception as e:
                response = {
					"ok": False,
					"error": str(e),
				}

            send_to_socket(conn, response)
            conn.close()

            if command == 'shutdown':
                self.socket_.close()
                self.shutdown_ = True
                break
