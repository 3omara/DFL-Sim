import time
import socket
import sys
import pickle
from typing import Any
from networking.address import Address
from networking.settings import log_mean, log_sigma, latency
from helpers import log_sampler

class Transmission:
	_link_registry: dict[tuple[Address, Address], float] = {}

	@classmethod
	def get_transmission_speed(cls, source: Address, target: Address):
		if (source, target) not in cls._link_registry:
			cls._link_registry[(source, target)] = log_sampler(log_mean, log_sigma)
		return cls._link_registry[(source, target)]

# class Latency
	
def recv_exact(s: socket.socket, n: int, raise_err: bool = True) -> bytes:
	data = bytearray()
	while len(data) < n:
		chunk = s.recv(n - len(data))
		if not chunk and raise_err:
			raise ConnectionError("Socket closed")
		elif not chunk:
			break
		data.extend(chunk)
	
	return bytes(data)

def read_from_socket(s: socket.socket) -> Any:
	header = int.from_bytes(recv_exact(s, 4, False), "big")
	data = recv_exact(s, header)
	return pickle.loads(data)

def send_to_socket(s: socket.socket, msg: Any):
	data = pickle.dumps(msg)
	header = (len(data)).to_bytes(4, "big")
	s.sendall(header)
	s.sendall(data)

def send_to_socket_bandwidth_limited(
		s: socket.socket, 
		msg: Any):
	data = pickle.dumps(msg)
	header = (len(data)).to_bytes(4, "big")
	bandwidth_bps = Transmission.get_transmission_speed(
		Address(*s.getsockname()),
		Address(*s.getpeername()))
	transmission_time = len(data) * 8/ bandwidth_bps + latency
	# s.sendall(header + data)
	start = time.perf_counter()
	try:
		s.sendall(header + data)
	finally:
		elapsed = time.perf_counter() - start
		remaining = transmission_time - elapsed
		if remaining > 0:
			time.sleep(remaining)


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
