
# reads from socket until "\r\n"
def read_from_socket(s):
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
def send_to_socket(s, msg):
#	print "respond : %s" % msg
	s.sendall((str(msg) + "\r\n").encode("utf-8"))