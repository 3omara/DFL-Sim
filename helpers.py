import threading

class Daemon(threading.Thread):
	def __init__(self, obj, method):
		threading.Thread.__init__(self)
		self.obj_ = obj
		self.method_ = method
		# self.daemon = True

	def run(self):
		getattr(self.obj_, self.method_)()