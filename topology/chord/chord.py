#!/bin/python
import sys
import socket
import threading
import random
import time

from topology.chord.address import inrange, ChordAddress as Address
from topology.chord.remote import ChordRemote as Remote
from topology.chord.settings import *
from networking.network import *
from trainer.model import Model
from topology.node import Node
from typing import Any

def repeat_and_sleep(sleep_time):
	def decorator(func):
		def inner(self, *args, **kwargs):
			while 1:
				time.sleep(sleep_time)
				if self.shutdown_:
					return
				ret = func(self, *args, **kwargs)
				if not ret:
					return
		return inner
	return decorator

def retry_on_socket_error(retry_limit):
	def decorator(func):
		def inner(self, *args, **kwargs):
			retry_count = 0
			while retry_count < retry_limit:
				try:
					ret = func(self, *args, **kwargs)
					return ret
				except socket.error:
					# exp retry time
					time.sleep(2 ** retry_count)
					retry_count += 1
			if retry_count == retry_limit:
				self.shutdown_ = True
				sys.exit(-1)
		return inner
	return decorator


# deamon to run Local's run method
class Daemon(threading.Thread):
	def __init__(self, obj, method):
		threading.Thread.__init__(self)
		self.obj_ = obj
		self.method_ = method
		self.daemon = True

	def run(self):
		getattr(self.obj_, self.method_)()

# class representing a local peer
#class Local(ABC):
class Local(Node):
	def __init__(self, local_address: Address, remote_address: Address, model: Model, trainer_kwargs: dict[str, Any]):
		super().__init__(local_address, model, trainer_kwargs)
		# list of successors
		self.successors_: list[Address] = []
		# initially no commands
		self.command_ = []
		self.finger_: list[Remote] = []
		# join the DHT
		self.join(remote_address)

	# # logging function
	# def log(self, info: str):
	# 	f = open("/tmp/chord.log", "a+")
	# 	f.write(str(self.id()) + " : " +  info + "\n")
	# 	f.close()

	@property
	def daemon_methods(self) -> list[str]:
		return ["run", "fix_fingers", "stabilize", "update_successors"]

	def id(self, offset: int = 0) -> str:
		return (self.address_.__hash__() + offset) % SIZE
	
	def join(self, remote_address: Address = None):
		# initially just set successor
		self.finger_ = list(map(lambda x: None, range(LOGSIZE)))

		self.predecessor_ = None

		if remote_address:
			remote = Remote(remote_address)
			self.finger_[0] = remote.find_successor(self.id())
		else:
			self.finger_[0] = self
		# self.log("joined")

	# is this id within our range?
	def is_ours(self, id: int) -> bool:
		assert id >= 0 and id < SIZE
		return inrange(id, self.predecessor_.id(1), self.id(1))

	@repeat_and_sleep(STABILIZE_INT)
	@retry_on_socket_error(STABILIZE_RET)
	def stabilize(self) -> bool:
		# self.log("stabilize")
		suc = self.successor()
		# We may have found that x is our new successor iff
		# - x = pred(suc(n))
		# - x exists
		# - x is in range (n, suc(n))
		# - [n+1, suc(n)) is non-empty
		# fix finger_[0] if successor failed
		if suc.id() != self.finger_[0].id():
			self.finger_[0] = suc
		x = suc.predecessor()
		if x != None and \
		   inrange(x.id(), self.id(1), suc.id()) and \
		   self.id(1) != suc.id() and \
		   x.ping():
			self.finger_[0] = x
		# We notify our new successor about us
		self.successor().notify(Remote(self.address_))
		# Keep calling us
		return True

	def notify(self, remote: Remote):
		# Someone thinks they are our predecessor, they are iff
		# - we don't have a predecessor
		# OR
		# - the new node r is in the range (pred(n), n)
		# OR
		# - our previous predecessor is dead
		# self.log("notify")
		if remote.id() == self.id():
			return
		if self.predecessor() == None or \
		   inrange(remote.id(), self.predecessor().id(1), self.id()) or \
		   not self.predecessor().ping():
			self.predecessor_ = remote

	@repeat_and_sleep(FIX_FINGERS_INT)
	def fix_fingers(self) -> bool:
		# Randomly select an entry in finger_ table and update its value
		# self.log("fix_fingers")
		i = random.randrange(LOGSIZE - 1) + 1
		self.finger_[i] = self.find_successor(self.id(1<<i))
		# Keep calling us
		return True

	@repeat_and_sleep(UPDATE_SUCCESSORS_INT)
	@retry_on_socket_error(UPDATE_SUCCESSORS_RET)
	def update_successors(self) -> bool:
		# self.log("update successor")
		suc = self.successor()
		# if we are not alone in the ring, calculate
		if suc.id() != self.id():
			successors = [suc]
			suc_list = suc.get_successors()
			if suc_list and len(suc_list):
				successors += suc_list
			# if everything worked, we update
			self.successors_ = successors
		return True

	def get_successors(self) -> list[Address]:
		# self.log("get_successors")
		return list(map(lambda node: Address(node.address_.ip, node.address_.port), self.successors_[:N_SUCCESSORS-1]))

	def successor(self) -> Remote:
		# We make sure to return an existing successor, there `might`
		# be redundance between finger_[0] and successors_[0], but
		# it doesn't harm
		for remote in [self.finger_[0]] + self.successors_:
			if remote.ping():
				self.finger_[0] = remote
				return remote
		self.shutdown_ = True
		sys.exit(-1)

	def predecessor(self):
		return self.predecessor_

	#@retry_on_socket_error(FIND_SUCCESSOR_RET)
	def find_successor(self, id: int) -> Remote:
		# The successor of a key can be us iff
		# - we have a pred(n)
		# - id is in (pred(n), n]
		# self.log("find_successor")
		if self.predecessor() and \
		   inrange(id, self.predecessor().id(1), self.id(1)):
			return Remote(self.address_)
		node = self.find_predecessor(id)
		return node.successor()

	#@retry_on_socket_error(FIND_PREDECESSOR_RET)
	def find_predecessor(self, id: int) -> Remote:
		# self.log("find_predecessor")
		node = self
		# If we are alone in the ring, we are the pred(id)
		if node.successor().id() == node.id():
			return node
		while not inrange(id, node.id(1), node.successor().id(1)):
			node = node.closest_preceding_finger(id)
		return node

	def closest_preceding_finger(self, id: int) -> Remote:
		# first fingers in decreasing distance, then successors in
		# increasing distance.
		# self.log("closest_preceding_finger")
		for remote in reversed(self.successors_ + self.finger_):
			if remote != None and inrange(remote.id(), self.id(1), id) and remote.ping():
				return remote
		return Remote(self.address_)

	def run(self):
		# should have a threadpool here :/
		# listen to incomming connections
		self.socket_ = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
		self.socket_.bind((self.address_.ip, int(self.address_.port)))
		self.socket_.listen(10)

		while 1:
			# self.log("run loop")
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
				if command == 'successor':
					successor = self.successor()
					response["result"] = successor.address_
				if command == 'predecessor':
					# we can only reply if we have a predecessor
					if self.predecessor_ != None:
						predecessor = self.predecessor_
						response["result"] = predecessor.address_
				if command == 'find_successor':
					successor = self.find_successor(data["id"])
					response["result"] = successor.address_
				if command == 'closest_preceding_finger':
					closest = self.closest_preceding_finger(data["id"])
					response["result"] = closest.address_
				if command == 'notify':
					npredecessor = Address(data["ip"], data["port"])
					self.notify(Remote(npredecessor))
				if command == 'get_successors':
					response["result"] = self.get_successors()
				if command == 'pull':
					self.pull(data["message"])
			except Exception as e:
				response = {
					"ok": False,
					"error": str(e),
				}	

			# or it could be a user specified operation
			# for t in self.command_:
			# 	if command == t[0]:
			# 		result = t[1](request)

			send_to_socket(conn, response)
			conn.close()

			if command == 'shutdown':
				self.socket_.close()
				self.shutdown_ = True
				# self.log("shutdown started")
				break
		# self.log("execution terminated")

	# def register_command(self, cmd, callback):
	# 	self.command_.append((cmd, callback))

	# def unregister_command(self, cmd):
	# 	self.command_ = filter(lambda t: True if t[0] != cmd else False, self.command_)