import threading
import math
import random

class Daemon(threading.Thread):
	def __init__(self, obj, method):
		threading.Thread.__init__(self)
		self.obj_ = obj
		self.method_ = method
		# self.daemon = True

	def run(self):
		getattr(self.obj_, self.method_)()

def log_sampler(mean, sigma):
	mu = math.log(mean) - sigma**2 / 2
	return random.normalvariate(mu, sigma)