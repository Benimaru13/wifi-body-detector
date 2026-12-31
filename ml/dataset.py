from torch.utils.data import Dataset, DataLoader
import torch
from torchvision.io import decode_image
from pathlib import Path
from preprocessing.feature_extraction import b_apts, b_phase
from preprocessing.feature_extraction import csi_timestamps
import numpy as np

project_root = Path(__file__).resolve().parent.parent
pose_session_path = project_root / "data" / "pose_session.npz"

window_size = 100

class WifiDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        

    def __len__(self):
        return len(self.X)
    

    def __getitem__(self, idx):
        return (self.X[idx], self.y[idx])


# HELPER FUNCTIONS
# build_data_windows creates the X and y datasets from the data collected and returns them as X, y
def build_data_windows():    
    X_input = []
    y_output = []

    csi_features = np.vstack([b_apts, b_phase])

    mean = np.mean(csi_features, axis=1, keepdims=True)
    std = np.std(csi_features, axis=1, keepdims=True)
    epsilon = 1e-6

    csi_norm = (csi_features - mean) / (std + epsilon)

    N_csi = csi_norm.shape[1]
    landmarks = []

    # Extract the timestamps for the pose session
    with np.load(str(pose_session_path)) as pose_data:
    # 1. List all array names stored inside the file

        pose_timestamps = pose_data["timestamps"]
        landmarks = pose_data["landmarks"]

        # Iterate through the normalized data and build the data samples
        for end_idx in range(window_size, N_csi, 10): # the stride is 10 timestamps (~0.1 seconds)
            window = csi_norm[:, end_idx - window_size: end_idx]
            
            win_time = csi_timestamps[end_idx - 1]
            if win_time > pose_timestamps[0] and win_time < pose_timestamps[-1]: # as long as the timestamp is valid
                pose_idx = np.argmin(np.abs(pose_timestamps - win_time)) # find the nearest pose index that maps to the timestamp
                pose_ldmks = landmarks[pose_idx].reshape(-1)
                # add the landmarks and time windows to the datasets
                y_output.append(pose_ldmks)
                X_input.append(window)

    X = np.stack(X_input).astype(np.float32)
    y = np.stack(y_output).astype(np.float32)
    return X, y


