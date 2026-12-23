"""
This program deals with the extraction of features from the CSI data and 
sanitization of the CSI data to remove hardware related discrepancies
"""

import numpy as np
from scipy import constants

src_file = "./data/synthetic_csi_data.mat"
csi_data = load(src_file).csi
print(size(csi_data))

amplitude = 0.0
phase = 0.0

