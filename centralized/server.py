from networking.address import Address
from trainer.model import Model
from centralized.remote import Remote
from trainer.averagers import fedavg
import socket
import json
from networking.network import *
from helpers import Daemon
from decorators import repeat_and_sleep, repeat_until_shutdown
from globals import STABILIZE_INT
import threading
from trainer.trainer import Tester
from centralized.settings import *

class Server:
    def __init__(self, 
                 address: Address, 
                 bandwidth:float, 
                 model:Model, 
                 tester_kwargs: dict[str, any]):
        self.address_ = address
        self.shutdown_ = False
        self.daemons_: dict[str, Daemon] = {}
        self.bandwidth = bandwidth
        self.model = model
        self.buffer: list[Model] = []
        self.clients: set[Remote] = set()
        self.is_model_received = threading.Condition()
        self.tester = Tester(**tester_kwargs)
        self.round = 0
        
    def id_(self):
        return hash(self.address_) % SIZE

    def shutdown(self):
        self.shutdown_ = True
        self.socket_.shutdown(socket.SHUT_RDWR)
        self.socket_.close()

    def ping(self) -> bool:
        return True

    def notify(self, remote: Remote):
        self.clients.add(remote)

    def push(self):
        for client in self.clients:
            client.push(self.model)

    def start(self):
        self.daemons_['run'] = Daemon(self, "run")
        self.daemons_['train'] = Daemon(self, "train")
        self.daemons_['stabilize'] = Daemon(self, "stabilize")
        for key in self.daemons_:
            self.daemons_[key].start()
    
    @repeat_until_shutdown
    def train(self) -> bool:
        with self.is_model_received:
            self.is_model_received.wait_for(
                lambda: len(self.clients) > 0 and (len(self.buffer) >= len(self.clients))
                )
            buffer_copy = self.buffer.copy()
            self.buffer.clear()

        state_dicts = [m.load_state_dict() for m in buffer_copy]
        avg_model = fedavg(state_dicts)

        self.model = Model.save_state_dict(self.id_(), avg_model)
        self.push()
        if (self.round + 1) % 100 == 0:
            avg_loss, accuracy = self.tester.evaluate(avg_model)
            print(f"Round: {self.round + 1}, Average Loss: {avg_loss}, Accuracy: {accuracy}")
        self.round += 1
        return True

    @repeat_and_sleep(STABILIZE_INT)
    def stabilize(self):
        if self.clients is None:
            return
        
        for client in self.clients.copy():
            if not client.ping():
                self.clients.remove(client)
    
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
            command = request.split(' ')[0]

            # we take the command out
            request = request[len(command) + 1:]

            # default : "" = not respond anything
            result = json.dumps("")

            if command == 'notify':
                client = Address(request.split(' ')[0], int(request.split(' ')[1]))
                self.notify(Remote(client))
            if command == 'push':
                time.sleep(self.model.size * 8/ self.bandwidth)
                result = json.dumps(self.model)
            if command == 'pull':
                with self.is_model_received:
                    self.buffer.append(Model.from_disk(
                        id_=int(request.split(' ')[0]),
                        timestamp=float(request.split(' ')[1])))
                    self.is_model_received.notify()
                    # result = json.dumps(str(True))

            send_to_socket(conn, result)
            conn.close()

            if command == 'shutdown':
                self.socket_.close()
                self.shutdown_ = True
                break
