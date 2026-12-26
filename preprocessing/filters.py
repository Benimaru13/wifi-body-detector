from scipy import butter, sosfiltfilt
import numpy as np

# Filter hyperparameters
win_size = 9 # Looks at 4 samples before + current sample = 5-sample trailing window
hampel_threshold = 3.0 # Standard 3-sigma threshold for outlier detection
low_cutoff = 0.3       # High-pass cutoff (Hz): blocks 0 Hz static wall reflections
high_cutoff = 10.0     # Low-pass cutoff (Hz): blocks 60 Hz electrical hum & fast noise

# FILTERS FOR THE DIGITAL SIGBAL 
# Hampel Filter
def hampel_filter(data, numOfSamples):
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
