import numpy as np
from scipy import constants
from scipy.io import savemat

sampling_freq = 100
time_period = 5
human_freq = 2.0 # motion freq of waving is around 2 Hz
A_static = 10.0
A_human = 0.8 # arbitrary values for the amplitudes but the static is much larger (12.5x)
noise_std = 0.2

# CREATING THE TWO 1D AXES
time = np.linspace(0.0, time_period, num=(sampling_freq * time_period), endpoint=False)

k_lower = np.arange(-26, 0, 1)
k_higher = np.arange(1, 27, 1)

k_arr = np.concatenate((k_lower, k_higher))

freq_k = 2.412e9 + k_arr * 312.5e3 # this is an array of the freq bands across the 2.4GHz channel

# MOVING HAND X AND Y COORDINATES
#    ( x , y ) The coordinates of the Transmitter and Receiver in Euclidean space
tx = (0.0, 0.0)
rx = (3.0, 0.0)

# intialize the coordinates of the moving hand 
rng = np.random.default_rng()

hand_x = rng.uniform(low=1.49, high=1.52, size=len(time)) # hand jitters along the x axis so the coords are random
hand_y = np.sin(2 * constants.pi * human_freq * time) # hand oscilates up and down at 2 Hz along the y axis.

hand_coord = np.column_stack((hand_x, hand_y))

# CALCULATE THE TX -> HAND DISTNACE AND THE RX -> HAND DISTANCE
def distance(obj1, obj2):
    return obj1 - obj2

dist_tx_hand_x = distance(hand_x, tx[0])
dist_tx_hand_y = distance(hand_y, tx[1])
dist_rx_hand_x = distance(hand_x, rx[0])
dist_rx_hand_y = distance(hand_y, rx[1])

dist_tx_hand = np.hypot(dist_tx_hand_x, dist_tx_hand_y)
dist_rx_hand = np.hypot(dist_rx_hand_x, dist_rx_hand_y)

d_human = dist_tx_hand + dist_rx_hand

tau_human = d_human / constants.c # propagation time delay information of the moving hand

# CALCULATE AND AMALGAMATE THE TIME BOUND WAVE FUNCTIONS OF THE HAND MOTION AND THE BOUNCING OFF WALLS
freq_k_0 = freq_k[np.newaxis, :] # The frequency bands represented as a 2D array

# compute the wave that bounces off the human hand
H_human = A_human * constants.e**(-1j * 2 * np.pi * freq_k_0 * tau_human[:, np.newaxis])

# compute the wave that bounces off the walls (static_clutter)
tau_0 = 4.0 / constants.c 
H_static = A_static * constants.e**(-1j * 2 * np.pi * freq_k_0 * tau_0)

# combine the waves
H_clean = H_static + H_human # now each channel (52 of them) has CSI information containing the magnitude of the wave and the phase shift (tau)

# ADD THERMAL NOISE AND HARDWARE FLUCTUATIONS TO THE CSI DATA
thermal_noise = noise_std * (rng.standard_normal(H_clean.shape) + 1j * rng.standard_normal(H_clean.shape))

# hardware fluctuations
beta = rng.uniform(low=-np.pi, high=np.pi, size=(500, 1)) # carrier phase offset
esp = rng.uniform(low=-50e-9, high=50e-9, size=(500,1))  # package detection delay
delta_f = k_arr * 312.5e3

phase_offset = constants.e**(-1j * (2 * np.pi * delta_f * esp + beta))

H_corrupted = H_clean * phase_offset + thermal_noise # multiply the phase_offset so it rotates the H_cleaned phase

# manual outlier injection
H_corrupted[20] *= 5
H_corrupted[57] *= 5
H_corrupted[150] *= 5
H_corrupted[375] *= 5

# SAVE THE OUTPUTTED CSI DATA AS A .MAT FILE
csi_dic = {"H_corrupted": H_corrupted, "time": time, "hand coordinates": hand_coord}
savemat("synthetic_csi_data.mat", csi_dic)

amp = np.abs(H_corrupted)
phase = np.angle(H_corrupted)

print("amp: ", amp, "phase: " , phase)