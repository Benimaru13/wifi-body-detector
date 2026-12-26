"""
This program deals with the extraction of features from the CSI data and 
sanitization of the CSI data to remove hardware related discrepancies
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import constants
from filters import hampel_filter, butter_filter

sampling_freq = 100
low_cutoff = 0.5       # High-pass cutoff (Hz): blocks 0 Hz static wall reflections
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

# update the sampling freq to match the ACTUAL SAMPLING FREQ OF THE ESP32
sampling_freq = 1.0 / np.mean(np.diff(time))

# Extract magnitude and phase shift of the complex waveform.
amplitudes = abs(waveform)  
phase_shift = np.angle(waveform)

# Apply the hampel and butterworth filter on the magnitudes

h_filter = np.array([hampel_filter(row) for row in amplitudes])

b_filter = butter_filter(h_filter, [low_cutoff, high_cutoff], btype='bandpass', analog=False, output='sos', fs=sampling_freq)

subcarrier_idx = np.arange(52)

# Static wifi wave sample
static_wifi = np.ones(len(amplitudes[0])) * 3

static_wifi[115] *= 3
static_wifi[145] *= 1.2
static_wifi[172] *= 3
static_wifi[302] *= .5
static_wifi[141] *= .05
static_wifi[545] *= 3

# Fast fourier Transform of the signal
fft_wave = np.fft.rfft(a=b_filter, n=len(time), axis=1 )
numSamples = b_filter.shape[1]
fft_mag = np.abs(fft_wave) * 2 / numSamples
freq_bins = np.fft.rfftfreq(n=numSamples, d=1/sampling_freq) # n is the number of samples and d is the time internval between samples. 
                                                             # (so with a freq of 100Hz, the time interval is 0.01 (1 / 100)

# Heat map of the CSI waves magnitude with time
mesh = plt.pcolormesh(time, subcarrier_idx, b_filter, cmap='viridis', shading='auto')
plt.figure(1, figsize=(8,4))
plt.colorbar(mesh, label='Intensity')
plt.xlim(5,10)
plt.xlabel("Time in Seconds")
plt.title("Heat map of CSI Amplitudes across SubCarriers")

plt.figure(2, figsize=(8,4))
plt.plot(time, amplitudes[0], color="red", label="amplitude waveform")
plt.plot(time, b_filter[0], color="blue", label="butter_filtered waveform")
plt.plot(time, static_wifi, color="orange", label="normal wifi signal")
plt.xlim(5,10)
plt.xlabel("Time elasped in Seconds")
plt.ylabel("Amplitude of the wave")
plt.title("Line graph of the Magnitude of hte CSI waveform.")
plt.legend(loc = 'upper left')

# plot the magnitude (absolute value of the freq wave) against the freqnuency bins to see the underlying frequencies
plt.figure(3, figsize=(10,5))
fft_mesh = plt.pcolormesh(freq_bins, subcarrier_idx, fft_mag, shading='auto') 
plt.colorbar(fft_mesh, label='Intensity')
plt.grid(True)
plt.xlabel('Frequency bins')
plt.ylabel('Subcarrier indexes')
plt.title("Heat map of Fourier Transform of the Waveform")
plt.xlim(0,5) # focus on frequencies between 0 and 15Hz
# plt.legend(loc = "upper right")

plt.show()


        
        