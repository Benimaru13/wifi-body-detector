import numpy as np
from scipy import constants
import matplotlib.pyplot as plt

sampling_freq = 1000 # the sampling frequency in Hz
time_period = 2 # Sampling Time period
freq = 50 # the frequency of the underlying wave
stable_jitter = 3.0 #db
w_size = 8

time = np.linspace(0,time_period, (sampling_freq * time_period), endpoint=False) # endpoint = False prevents spectral leakage when FFT is applied

# This allows you to add noise to the waveform
avg_snr_db = 30 #to know what hte wave distributinoi is centered on
 
# calculate the standard deviation from the power
std_dev = stable_jitter

# add noise to the original waveform
signal = np.round(np.random.normal(avg_snr_db, std_dev, size=len(time)))
print("noise : " , signal)

print("time :", time)

# Filters for the Digital Signals 
# Trailing Window size = 9
# Hampel Filter
filtered = np.zeros(len(time))

for i in range(len(time)):
    window = signal[max(i-w_size, 0): i + 1] # 
    med_value = np.median(window)
    mad = abs(signal[i] - med_value)
    z_outlier = 1.4826 * std_dev

    #if the value is an outlier
    if (mad > z_outlier):
        sensor_data = np.median(window)
    else:
        sensor_data = signal[i]

    filtered[i] = sensor_data

# Moving Median Filter
median_filter = np.zeros(len(time))
for i in range(len(time)):
    window = signal[max(i-w_size, 0): i + 1] # Trailing window size is 9 
    med_value = np.median(window)
    median_filter[i] = med_value

# Visualize signals as plots
plt.plot(time, signal, color='black')
plt.plot(time, filtered, color='blue') # the hampel filter only removes outliers
plt.plot(time, median_filter, color='red') # the median is less sensitive
plt.show()

