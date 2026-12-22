import numpy as np
from scipy import constants, signal
from scipy.signal import butter, sosfiltfilt
import matplotlib.pyplot as plt

# 1. SIMULATION PARAMETERS
sampling_freq = 100   # Samples per second (Hz). Since real ESP32 CSI is usually 50–100 Hz, we use 100 Hz
time_period = 3    # Total duration of capture in seconds
human_freq = 2.0       # Simulated hand-wave speed (2 cycles per second)
elec_freq = 60.0        # electrical interference (60 Hz) from the power lines

# Physical signal components 
static_clutter = 30.0  # 0 Hz DC offset caused by constant reflections off walls/furniture (clutter)
noise_std = 1.5        # Standard deviation of zero-mean thermal noise

# Filter hyperparameters
win_size = 9 # Looks at 4 samples before + current sample = 5-sample trailing window
hampel_threshold = 3.0 # Standard 3-sigma threshold for outlier detection
low_cutoff = 0.3       # High-pass cutoff (Hz): blocks 0 Hz static wall reflections
high_cutoff = 10.0     # Low-pass cutoff (Hz): blocks 60 Hz electrical hum & fast noise

# GENERATING WAVEFORMS
# time is an Array of timestamps
time = np.linspace(0.0,time_period, num=(sampling_freq * time_period), endpoint=False) # endpoint = False prevents spectral leakage when FFT is applied
numOfSamples = len(time)

# True Underlying waveform - Human Motion
motion = np.sin(2 * constants.pi * human_freq * time) # simulating human motion at 2 Hz

# Add Noise and disturbances due to environmental conditions and electrical hum
electrical_buzz = 0.6 * np.sin(2 * constants.pi * elec_freq * time) # the wave of the electrical power in the wires
thermal_noise = np.random.normal(loc=0.0, scale=noise_std, size=numOfSamples) # account for the gausian electrical noise caused by the jiggling of heated conductors

waveform = motion + electrical_buzz + thermal_noise + static_clutter

#print("noise : " , waveform)

#print("time :", time)

# FILTERS FOR THE DIGITAL SIGBAL 
# Hampel Filter
def hampel_filter(data):
    filtered_data = np.zeros(numOfSamples)
    k = 1.4826 

    for i in range(numOfSamples):
        # create the sliding window
        left = max(i - win_size, 0)
        right = i + 1 
        window = data[left : right]

        # calculate the median value and the Median Absolute Deviation (MAD)
        med_value = np.median(window)
        abs_deviation = np.abs(window - med_value) 
        m_a_d = np.median(abs_deviation)
        single_dev = np.abs(data[i] - med_value)
        sigma = k * m_a_d 

        # compare data points to the outlier limit and if it is past it, replace the outlier
        if (single_dev > (hampel_threshold * sigma)):
            value = med_value
        else:
            value = data[i]

        filtered_data[i] = value
    return filtered_data
    

# ButterWorth Bandpass filter
"""
butter(N, Wn, btype='low', analog=False, output='ba' or 'zpk' or 'sos', fs=None)
N is the order of the filter (aim for 3),
Wn is the critical frequency
btype is hte type of filter: low, high or bandpass or bandstop (default is lowpass)
returns b, a (two arrays) or two arrays and a float (z,p,k) or one array (sos)
fs is the sampling rate
"""
def butter_filter (data, Wn, btype, analog, output, fs, N=4):
    sos = butter(N=N, Wn=Wn, btype='bandpass', analog=analog, output='sos', fs=fs)

    b_filtered = sosfiltfilt(sos, data)
    return b_filtered

"""
fft.rfft (a, n=None, axis=-1, norm=None, out-None) 

Compute the one-dimensional discrete Fourier Transform for real input. 
This function computes the one-dimensional n-point discrete Fourier Transform (DFT) of a real-valued array by means of an 
efficient algorithm called the Fast Fourier Transform (FFT). 

Parameters: a : array_like Input array 
n : int, optional Number of points along transformation axis in the input to use. 
If n is smaller than the length of the input, the input is cropped. 
If it is larger, the input is padded with zeros. 
If n is not given, the length of the input along the axis specified by axis is used. 
axis : int, optional Axis over which to compute the FFT. If not given, the last axis is used. 
norm : {"backward", "ortho", "forward"}, optional Normalization mode (see numpy. fft ). Default is "backward". 
Indicates which direction of the forward/backward pair of transforms is scaled and with what normalization factor.
out : complex ndarray, optional If provided, the result will be placed in this array. It should be of the appropriate shape and dtype.
"""
def fourier_transform(data):
    ff_transform = np.fft.rfft(a=data, n=numOfSamples, axis=-1, norm=None, out=None)
    return ff_transform 

# first remove outliers with the Hampel filter
hampel_filtered = hampel_filter(waveform)

# pass the filtered data through butterWorth filter
butter_wave = butter_filter(hampel_filtered, [low_cutoff, high_cutoff], btype='bandpass', analog=False, output='sos', fs=sampling_freq)
print(butter_wave.shape)
# then apply the discrete fast fourier transform on the signal
fft_wave = fourier_transform(butter_wave)
fft_test = fourier_transform(motion)
print(fft_test, fft_test.shape)

# Generate frequency bins for the fourier transformed wave freqeuncy graph
freq_bins = np.arange(len(fft_wave)) / time_period

# Visualize waveforms as plots
plt.figure(1, figsize=(10, 5))
plt.plot(time, waveform, color='black', alpha=0.5, label='Raw Noisy Signal (+30 DC offset + 60Hz Hum + Randomm fluctuations)')
plt.plot(time, hampel_filtered, color='red', alpha=0.8, label='1. After Hampel Filter (Spikes Removed)')
plt.plot(time, motion, color='blue', linewidth=2, label='Human Motion (2 Hz)')
plt.plot(time, butter_wave, color='green', linewidth=2, linestyle='--', label='2. After Butterworth Bandpass (Recovered)')
plt.grid(True)
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude')
plt.title('Synthetic Wi-Fi CSI Time-Series Filtering Pipeline')
plt.legend(loc='center')

plt.figure(2, figsize=(10,5))
plt.title("Fourier Transform of the Waveform")
# plot the magnitude (absolute value of the freq wave) against the freqnuency bins to see the underlying frequencies
plt.plot(freq_bins, abs(fft_test), color='red') 
plt.plot(freq_bins, abs(fft_wave), color='purple', linewidth=2, linestyle='--', label='2. After Butterworth Bandpass (Recovered)')
plt.grid(True)
plt.xlabel('Frequency bins')
plt.ylabel('Magnitude of the frequencies')
# plt.xlim(0,15)

plt.tight_layout()
plt.show()
