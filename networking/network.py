import time
import socket
import sys

# reads from socket until "\r\n"
def read_from_socket(s: socket.socket):
	result = ""
	while 1:
		data = s.recv(256)
		message = data.decode("utf-8")
		if message[-2:] == "\r\n":
			result += message[:-2]
			break
		result += message
#	if result != "":
#		print "read : %s" % result
	return result

# sends all on socket, adding "\r\n"
def send_to_socket(s: socket.socket, msg: any):
#	print "respond : %s" % msg
	s.sendall((str(msg) + "\r\n").encode("utf-8"))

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