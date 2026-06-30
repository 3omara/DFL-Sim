import time
import socket
import sys
from functools import wraps

def repeat_and_sleep(sleep_time):
    def decorator(func):
        def inner(self, *args, **kwargs):
            while True:
                time.sleep(sleep_time)
                if self.shutdown_:
                    break
                ret = func(self, *args, **kwargs)
                if not ret:
                    break
        return inner
    return decorator

def retry_on_socket_error(retries):
    def decorator(func):
        def inner(self, *args, **kwargs):
            retry_count = 0
            while retry_count < retries:
                try:
                    ret = func(self, *args, **kwargs)
                    return ret
                except socket.error:
                    time.sleep(2 ** retry_count)
                    retry_count += 1

            if retry_count == retries:
                print("Retry limit reached: %s\n", func.__name__)
                self.shutdown_ = True
                sys.exit(-1)
        return inner
    return decorator

def repeat_until_shutdown(func):
    @wraps(func)
    def inner (self, *args, **kwargs):
        while not self.shutdown_:
            ret = func(self, *args, **kwargs)
            if not ret:
                break
    return inner
            