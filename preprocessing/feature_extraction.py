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

# update the sampling freq to match the ACTUAL SAMPLING FREQ OF THE ESP32
sampling_freq = 1.0 / np.mean(np.diff(time))

# Extract magnitude and phase shift of the complex waveform.
amplitudes = abs(waveform)  
phase_shift = np.angle(waveform)
unwrapped_phase = np.unwrap(phase_shift, axis=0) #remove the jumps that happen when the angles grow above +pi
                                                 # axis=0 so it unwraps for the same packet each time across subcarriers
true_idx = np.concatenate((np.arange(-26,0,1), np.arange(1,27,1)))

# detrend the phases by fitting a line to each packet across subcarriers
detrend_parameters = np.polyfit(true_idx, unwrapped_phase, deg=1) # fit a line to the unwrapped phase data. axis=0 is the slope, axis=1 is the intercept

slopes = detrend_parameters[0]
intercepts = detrend_parameters[1]

fitted_line = slopes[np.newaxis, :] * true_idx[:, np.newaxis] + intercepts[np.newaxis, :] # broadcast (1, 1375) and (52, 1) to give you (52, 1375)
print("fitted_line shape: ", fitted_line.shape)
sanitized_phase = unwrapped_phase - fitted_line
print("sanitized phase shape: ", sanitized_phase.shape)

# apply filters to the sanitized phase to remove outliers and isolate for the phase changes caused by human freq
h_phase = np.array([hampel_filter(row) for row in sanitized_phase])
b_phase = butter_filter(h_phase, [low_cutoff, high_cutoff], btype='bandpass', analog=False, output='sos', fs=sampling_freq)

# Apply the hampel and butterworth filter on the magnitudes

h_filter = np.array([hampel_filter(row) for row in amplitudes])

b_filter = butter_filter(h_filter, [low_cutoff, high_cutoff], btype='bandpass', analog=False, output='sos', fs=sampling_freq)

subcarrier_idx = np.arange(52)

# Fast fourier Transform of the signal
fft_wave = np.fft.rfft(a=b_filter, n=len(time), axis=1 )
numSamples = b_filter.shape[1]
fft_mag = np.abs(fft_wave) * 2 / numSamples
freq_bins = np.fft.rfftfreq(n=numSamples, d=1/sampling_freq) # n is the number of samples and d is the time internval between samples. 
                                                             # (so with a freq of 100Hz, the time interval is 0.01 (1 / 100)



# CHARTS AND VISUALIZATIONS
# Heat map of the CSI waves magnitude with time
plt.figure(1, figsize=(8,4))
mesh = plt.pcolormesh(time, subcarrier_idx, b_filter, cmap='viridis', shading='auto')
plt.colorbar(mesh, label='Intensity')
plt.xlim(5,10)
plt.xlabel("Time in Seconds")
plt.title("Heat map of CSI Amplitudes across SubCarriers")

plt.figure(2, figsize=(8,4))
plt.plot(time, amplitudes[0], color="red", label="amplitude waveform")
plt.plot(time, b_filter[0], color="blue", label="butter_filtered waveform")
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

# Phase Unwrapping and Linear detrending to remove packet-level clock timing offsets
print(phase_shift.shape)
fig, (ax1, ax2) = plt.subplots(1,2, num=4, figsize=(10,5))
for i in range(10):
    ax1.plot(unwrapped_phase[:, i*15], true_idx, label=f"packet {i*15}", ls=":" )
    ax2.plot(sanitized_phase[:, i*15], true_idx, ls="-" )

plt.ylabel("Subcarrier idx")
plt.xlabel("Phase shifts in radians")
ax1.set_title("Unsanitized Phase offset")
ax2.set_title("Sanitized Phase offset")

ax1.legend(loc="lower right")
ax2.legend(loc="lower right")

plt.figure(5)
cmesh = plt.pcolormesh(time, true_idx, b_phase, cmap='RdBu_r', vmin=-0.5, vmax=+0.5, shading='auto')
plt.colorbar(cmesh, label='Intensity')
plt.xlim(5,10)

plt.ylabel("Subcarrier idx")
plt.xlabel("time")
plt.title("Graph of the Phase offset intensity across subcarriers with respect to time")

plt.show()
        
        