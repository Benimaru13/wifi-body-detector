"""
This program deals with the extraction of features from the CSI data and 
sanitization of the CSI data to remove hardware related discrepancies
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import constants
from filters import hampel_filter, butter_filter

csi_file_path = "/Users/benchimaru/Documents/Local_Repos/wifi-body-detector/firmware/esp32-s3_csi_data_collection/csi_data.csv"
time = []
wifi_rows = [] # 64 is the number of subcarriers
with open(csi_file_path, mode='r', encoding='utf-8') as file:
    # skip the header row
    header = file.readline()
    i = 0
    for line in file:
       
        row = line.strip().split(" ")

        time.append(float(row[0]))
        num_subcarriers = int(row[1])
        data_text = row[4][1:-1]
        data = [int(n) for n in data_text.split(",")]

        imag = data[0::2]
        real = data[1::2]

        cplx = np.array(real) + np.array(imag) * 1j
        active_cplx = np.concatenate([cplx[1:27], cplx[38:64]])
        
        wifi_rows.append(active_cplx)

waveform = np.vstack(wifi_rows)
waveform = waveform.T 
print("waveform shape: ", waveform.shape)
print()
print("Time array: ", time)
print("Wifi waveform: ", waveform)

wave_amplitudes = abs(waveform)  
print("Magitude/Amplitude of the wave: ", wave_amplitudes)
print("Wave_amp shape", wave_amplitudes.shape)

phase_shift = np.angle(waveform)
print("Phase Shift (angle): ", phase_shift)
print("phase_shift shape: ", phase_shift.shape)

h_filter = waveform

plt.plot(time, wave_amplitudes[0], color='red')
plt.xlim(4.7,7)
plt.show()


        
        