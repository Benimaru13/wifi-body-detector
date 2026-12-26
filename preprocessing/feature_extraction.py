"""
This program deals with the extraction of features from the CSI data and 
sanitization of the CSI data to remove hardware related discrepancies
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import constants
from filters import hampel_filter, butter_filter

sampling_freq = 100
low_cutoff = 0.3       # High-pass cutoff (Hz): blocks 0 Hz static wall reflections
high_cutoff = 10.0     # Low-pass cutoff (Hz): blocks 60 Hz electrical hum & fast noise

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

# Extract magnitude and phase shift of the complex waveform.
amplitudes = abs(waveform)  
print("Magitude/Amplitude of the wave: ", amplitudes)
print("Wave_amp shape", amplitudes.shape)

phase_shift = np.angle(waveform)
print("Phase Shift (angle): ", phase_shift)
print("phase_shift shape: ", phase_shift.shape)

# Apply the hampel and butterworth filter on the magnitudes

h_filter = np.array([hampel_filter(row) for row in amplitudes])
print(h_filter.shape)

b_filter = butter_filter(h_filter, [low_cutoff, high_cutoff], btype='bandpass', analog=False, output='sos', fs=sampling_freq)
print(b_filter.shape)

subcarrier_freq = np.arange(52)
print(subcarrier_freq)

static_wifi = np.ones(len(amplitudes[0]))
static_wifi[15] *= 5
static_wifi[45] *= 1.2
static_wifi[72] *= 5
static_wifi[302] *= .5
static_wifi[141] *= .05
static_wifi[545] *= 5



mesh = plt.pcolormesh(time, subcarrier_freq, b_filter, cmap='viridis', shading='auto')
plt.figure(1, figsize=(8,4))
plt.colorbar(mesh, label='Intensity')
plt.xlim(4.7,10)
plt.title("Heat map of CSI Amplitudes across SubCarriers")

plt.figure(2, figsize=(8,4))
plt.plot(time, amplitudes[0], color="red", label="amplitude waveform")
plt.plot(time, b_filter[0], color="blue", label="butter_filtered waveform")
plt.plot(time, static_wifi, color="green", label="normal wifi signal")
plt.xlim(4.7,10)
plt.xlabel("Time elasped in Seconds")
plt.ylabel("Amplitude of the wave")
plt.title("Line graph of the Magnitude of hte CSI waveform.")
plt.legend(loc = 'upper left')
plt.show()


        
        