> **Status: Early development (pre-alpha).** The first end-to-end pipeline now runs: real Wi-Fi CSI from an ESP32-S3 is cleaned, filtered, and fed to a small 1D neural network. The next step is to check that the model's output actually matches the true pose. I will update this when I reach a new milestone.

This project explores how Wi-Fi signals can estimate human body poses through walls. It is a learning project about radio physics, digital signal processing (DSP), and embedded hardware, with a practical goal in mind: detecting falls, gestures, or pose-precise motion in another room without a camera.

A person moving in a room changes the Wi-Fi signal between a transmitter and a receiver. A small webcam records the person's pose at the same time. The model learns to map the Wi-Fi changes to the poses.

---

## How It Works

```
 ESP32-S3 (receiver)                    Mac / computer
 -------------------                    --------------
 Captures Wi-Fi CSI packets  --UDP-->  dual_recorder.py
 (ping to router at 100 Hz)            saves CSI + webcam pose landmarks
                                              |
                                              v
                                        feature_extraction.py
                                        clean, filter, and transform the signal
                                              |
                                              v
                                        dataset.py
                                        cut the signal into time windows
                                              |
                                              v
                                        train.py
                                        1D CNN maps each window to 33 body keypoints
```

The webcam pose comes from MediaPipe Pose Landmarker. It gives 33 body points (nose, shoulders, elbows, knees, and so on). Each point has `x`, `y`, and `z` values. The webcam is the "teacher": it tells the model the correct answer during training. At run time, the model should need only the Wi-Fi signal.

---

## Current Progress

### Done

- [x] Synthetic CSI generator (1D and 2D multi-subcarrier) for safe testing without hardware
- [x] Hampel filter (removes outlier spikes) and Butterworth bandpass filter (keeps the human motion band, 0.5–15 Hz)
- [x] Signal cleaning: complex CSI to amplitude and phase, phase unwrapping, and linear detrending across subcarriers
- [x] Frequency analysis: FFT and short-time FFT (STFT) charts. Hand motion showed a clear peak between 0.8 and 1.6 Hz
- [x] ESP32-S3 firmware: connects to Wi-Fi, pings the router at 100 Hz, captures CSI, and sends packets over UDP
- [x] Hardware receive-gain lock, so the captured signal stays stable over a session
- [x] Dual recorder: saves CSI packets and webcam pose frames together, with timestamps in milliseconds
- [x] PyTorch dataset: normalises the features and cuts them into 100-sample windows
- [x] First 1D CNN pose regressor, trained for 25 epochs on recorded data
- [x] First full pipeline run from recorded data to pose prediction

### In Progress

- [ ] Check that the model really learns. A first run finished, but we have not yet shown that its output matches the real pose. A good test: compare the model's error with a simple baseline that always predicts the same average pose
- [ ] Track validation loss in every epoch and save the best model weights

### Planned

- [ ] Plot predicted and true skeletons side by side to judge the result visually
- [ ] Better time alignment between CSI packets and pose frames
- [ ] Collect more data: different people, positions, motions, and a behind-wall setup
- [ ] Improve the model (larger network, or a model that uses time order across windows)
- [ ] Test with a solid wall between the person and the Wi-Fi link

---

## Tech Stack

| Layer | Tools |
| --- | --- |
| Hardware | ESP32-S3 DevKitC-1, home Wi-Fi router (transmitter), Mac with webcam |
| Firmware | C, ESP-IDF, PlatformIO, FreeRTOS, `esp_csi_gain_ctrl` component |
| Signal processing | Python, NumPy, SciPy (`butter`, `sosfiltfilt`, `stft`, `unwrap`) |
| Vision teacher | OpenCV, MediaPipe Pose Landmarker |
| Machine learning | PyTorch (`nn.Conv1d`, `nn.MSELoss`, `DataLoader`) |
| Plots | Matplotlib |
| Platform | macOS for development. The Python pipeline also runs on Linux and Windows, except `python/rssi_polling.py`, which uses a macOS-only library |

---

## Repository Layout

```
docs/                       README, requirements, and project handover notes
preprocessing/
  filters.py                Hampel and Butterworth filters
  feature_extraction.py     reads the CSI file, cleans and filters it, makes charts
  dual_recorder.py          records CSI over UDP and webcam poses at the same time
ml/
  dataset.py                builds normalised 100-sample windows paired with poses
  model.py                  1D CNN pose regressor
  train.py                  80/20 split, training loop, validation
firmware/
  esp32-s3_csi_data_collection/   ESP-IDF firmware that sends CSI over UDP
  mac_udp_receiver.py       small test script to receive UDP packets on the Mac
models/
  pose_landmarker_lite.task MediaPipe pose model used by the dual recorder
data/                       CSI recordings (most data files are not tracked by git)
python/                     early study scripts (RSSI polling, synthetic CSI, filters)
```

---

## Setup

### 1. Python side (needed for DSP and training)

You need Python 3.11 or newer on macOS, Linux, or Windows.

note: For my pose detection model, the mediapipe solutions landmarks were discontinued for python 3.13 and higher so the Mediapipe Tasks API was instead used.

```bash
# 1. Clone the repo
git clone https://github.com/Benimaru13/wifi-body-detector.git
cd wifi-body-detector

# 2. Make a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install the dependencies
pip install -r docs/requirements.txt
```

Note: `pyobjc-framework-CoreWLAN` only installs on macOS. If you use Linux or Windows, remove that line from `docs/requirements.txt` first.

### 2. ESP32-S3 firmware (only needed to record new data)

You need an ESP32-S3 board, PlatformIO, and the ESP-IDF toolchain.

```bash
cd firmware/esp32-s3_csi_data_collection
```

Create `src/secrets.h` (ignored by git) with your Wi-Fi details and the IP address of the computer that will receive the packets:

```c
#define WIFI_SSID "your-wifi-name"
#define WIFI_PASSWORD "your-wifi-password"
#define MAC_IP "192.168.1.xx"   // IP address of your computer
#define UDP_PORT 5005           // port the recorder listens on
```

Then build and flash the board:

```bash
pio run -t upload
pio device monitor
```

The board joins your Wi-Fi network, pings the router at 100 Hz, and sends CSI packets by UDP to port **5005** on the receiver address. Your router acts as the transmitter.

### 3. Record a session (CSI + webcam poses)

Close other programs that use the webcam. Run this **from the project root**, while the board is powered and sending packets:

```bash
python -m preprocessing.dual_recorder
```

- The recorder listens on UDP port 5005 and writes CSI packets to `data/csi_data.csv`.
- It opens the webcam and shows only the detected skeleton. Move into the camera view.
- Press **q** in the camera window to stop. The pose data is saved to `data/pose_session.npz`.
- Both files are ignored by git, so each session stays on your computer.

### 4. Clean the signal and view the charts

```bash
python -m preprocessing.feature_extraction
```

This reads `data/csi_data.csv`, cleans and filters the signal, and shows amplitude, phase, FFT, and STFT charts. Close the chart windows to finish.

### 5. Train the model

```bash
python -m ml.train
```

This builds the windows from the saved CSI and pose files, trains the 1D CNN for 25 epochs, and prints the training and validation error.

---

## Known Limitations

- **Setting up is not yet automated.** The Wi-Fi name, password, and receiver IP must be edited by hand in the firmware, and the data files are not included in the repo. I am working to make it so that it is easy to set up and use for non-technical people :)
- **Only one recording session so far.** The model can memorise one session, so a low training error alone does not prove that it learned the motion.
- **No saved model yet.** Training does not save weights, and validation runs only once, at the end.
- **The validation split is not isolated.** Feature normalisation uses the whole recording, including the validation part.
- **Line-of-sight only for now.** The behind-wall case is the long-term goal and is not tested yet.

---

## Reference

- Wi-Fi CSI calibration notes: https://ruview.blog/wifi-csi-calibration/
- Wi-Fi CSI Wireless Sensing and CSI processing notes: https://tns.thss.tsinghua.edu.cn/wst/docs/model/
- Inspiration behind Pose sensing and gesture recognition: http://dl.acm.org/doi/epdf/10.1145/3307334.3326081