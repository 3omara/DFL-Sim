from networking.address import Address
from networking.network import *
from trainer.model import Model
from typing import Optional
from topology.centralized.remote import Remote
import socket
from topology.centralized.settings import *
from topology.node import Node
import pickle

class Client(Node):
	def __init__(self, 
			  address: Address, 
			  model:Optional[Model], 
			  trainer_kwargs: dict[str, any]):
		super().__init__(address, model, trainer_kwargs)

	@property
	def daemon_methods(self) -> list[str]:
		return ['run', 'train']
	
	def id(self, offset: int = 0) -> int:
		return hash(self.address_) % SIZE
	
	def join(self, server: Address) -> None:
		self.neighbors.add(Remote(server))
		Remote(server).notify(Remote(self.address_))

	# @repeat_until_shutdown
	# def train(self) -> bool:
	# 	with self.is_model_received:
	# 		self.is_model_received.wait_for(lambda: len(self.buffer) > 0)
	# 		global_model = self.buffer.pop()
	# 	new_state_dict = self.trainer.train_local_steps(
	# 		state_dict=global_model.load_state_dict(),
	# 		num_steps=NUM_LOCAL_STEPS)
	# 	self.model = Model.save_state_dict(self.id_(), new_state_dict)
	# 	self.push()
	# 	return True

	def run(self) -> None:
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

			if command != 'shutdown':
				try:
					result = getattr(self, data.pop("method"))(**data)
					response["result"] = result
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
