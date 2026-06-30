import hashlib

class Address:
	def __init__(self, ip, port):
		self.ip = ip
		self.port = int(port)

	def __hash__(self):
		return int(hashlib.sha1((f"{self.ip}:{self.port}").encode()).hexdigest(), 16)
		
	def __lt__(self, other):
		return self.ip < other.ip or (self.ip == other.ip and self.port < other.port)

	def __eq__(self, other):
		return self.ip == other.ip and self.port == other.port

	def __str__(self):
		return f'["{self.ip}", {self.port}]'
	
	def __repr__(self):
		return f'["{self.ip}", {self.port}]'