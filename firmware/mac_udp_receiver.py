# Chibueze Benneth 
# Receive the wifi data via udp from the esp32 and then store it as a .csv

import socket
import time
from pathlib import Path

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))

project_root = Path(__file__).resolve().parent.parent
csi_file_path = (
    project_root
    / "firmware"
    / "esp32-s3_csi_data_collection"
    / "csi_data.csv"
)

with open(csi_file_path, mode="w", encoding="utf-8") as file:
    while True:
        data, addr = sock.recvfrom(1024)
        decoded_data = data.decode('utf-8')
        mac_time = time.monotonic_ns()

        print(f"This data packet was sent by {addr}")
        print(f"{mac_time} {decoded_data}")

        file.write(f"{mac_time} {decoded_data}")
