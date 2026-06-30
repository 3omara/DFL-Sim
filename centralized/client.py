from networking.address import Address
from networking.network import *
from trainer.model import Model
from typing import Optional
from centralized.remote import Remote
from helpers import Daemon
import socket
import json
from trainer.trainer import Trainer
from centralized.settings import *
import threading
from decorators import repeat_until_shutdown

class Client:
	def __init__(self, 
			  address: Address, 
			  bandwidth:float, 
			  model:Optional[Model], 
			  trainer_kwargs: dict[str, any]):
		self.address_ = address
		self.shutdown_ = False
		self.daemons_: dict[str, Daemon] = {}
		self.server_: Optional[Remote] = None
		self.bandwidth = bandwidth
		self.model = model
		self.trainer = Trainer(**trainer_kwargs)
		self.is_model_received = threading.Condition()
		self.buffer: list[Model] = []

	def id_(self):
		return hash(self.address_) % SIZE

	def shutdown(self):
		self.shutdown_ = True
		self.socket_.shutdown(socket.SHUT_RDWR)
		self.socket_.close()

	def start(self):
		self.daemons_['run'] = Daemon(self, "run")
		self.daemons_['train'] = Daemon(self, "train")
		for key in self.daemons_:
			self.daemons_[key].start()

	def ping(self) -> bool:
		return True

	def join(self, server: Address):
		self.server_ = Remote(server)
		self.server_.notify(Remote(self.address_))

	def push(self):
		if self.server_ is not None:
			self.server_.push(self.model)

	@repeat_until_shutdown
	def train(self) -> bool:
		with self.is_model_received:
			self.is_model_received.wait_for(lambda: len(self.buffer) > 0)
			global_model = self.buffer.pop()
		new_state_dict = self.trainer.train_local_steps(
			state_dict=global_model.load_state_dict(),
			num_steps=NUM_LOCAL_STEPS)
		self.model = Model.save_state_dict(self.id_(), new_state_dict)
		self.push()
		return True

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
