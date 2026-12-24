import socket

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))

while True:
    data, addr = sock.recvfrom(1024)
    decoded_data = data.decode('utf-8')

    print(f"This data packet was sent by {addr}")
    print(f"data: {decoded_data}")