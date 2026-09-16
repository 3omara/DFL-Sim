import socket
import threading
import time

from networking.network import send_to_socket, read_from_socket

msg1 = "Hello"
msg2 = "Henlo"

def open_socket():
    socket_ = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    socket_.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    socket_.bind(("127.0.0.1", 2300))
    socket_.listen(10)
    while 1:
        try:
            conn, addr = socket_.accept()
            data = read_from_socket(conn)
            assert data == msg1
            conn.sendall(msg2.encode("utf-8"))
            conn.close()
            socket_.close()
            break
        except socket.error:
            socket_.close()
            break
        
def test_send_to_socket_read_from_socket():
    socket_ = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    socket_.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    peer = threading.Thread(target=open_socket)
    peer.start()
    time.sleep(0.1)
    socket_.connect(("127.0.0.1", 2300))
    send_to_socket(socket_, msg1)
    data = b""
    while True:
        chunk = socket_.recv(4096)
        if not chunk:
            break
        data += chunk
    data = data.decode()
    assert data == msg2
    time.sleep(0.1)
    peer.join()
    socket_.close()

