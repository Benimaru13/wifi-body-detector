# Chibueze Benneth 
# Receive the wifi data via udp from the esp32 and then store it as a .csv

import socket

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))

with open("csi_data.csv", mode="w", encoding="utf-8") as file:
    while True:
        data, addr = sock.recvfrom(1024)
        decoded_data = data.decode('utf-8')

        print(f"This data packet was sent by {addr}")
        print(f"data: {decoded_data}")

        file.write(decoded_data)


