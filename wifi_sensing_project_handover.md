# Project Handover: Wi-Fi Through-Wall Sensing & Pose Estimation

## 1. Project Overview & Goals
* **Objective:** Build an end-to-end Wi-Fi sensing pipeline capable of detecting motion and estimating human body poses/presence behind solid walls using off-the-shelf Wi-Fi signals (Channel State Information / CSI) and machine learning.
* **Motivations:**
  1. Explore applied radio physics, signal processing, and embedded hardware (microcontrollers).
  2. Develop a strong, original engineering portfolio/resume project.
  3. Build deep technical intuition from first principles.

---

## 2. Strict AI Assistance Rules (CRITICAL)
**Read carefully before responding to the user:**
* **NO Code Generation / Copy-Paste Solutions:** Do **not** write complete scripts, boilerplate implementations, or solve coding problems for the user.
* **NO Existing Project Templates:** Do **not** direct the user to copy architectures or code from existing Wi-Fi CSI repos.
* **Role of AI:** Act strictly as a **conceptual guide, Socratic mentor, and technical reference**.
  * Explain underlying physics, math, and signal-processing concepts clearly.
  * Point the user toward official documentation, standard libraries, hardware specs, and search terms.
  * Help debug conceptual misunderstandings when the user hits a wall, letting them write, test, fail, and iterate on all code independently.

---

## 3. Environment & Hardware Context
* **Development Machine:** macOS laptop.
* **Current Hardware Available:** Home Wi-Fi router + macOS laptop (used for Phase 1 RSSI prototyping and Phase 2/3 software development).
* **Incoming Hardware:** **ESP32-S3** microcontroller development board (in transit; ~10 days arrival window).
* **Planned Setup:** Home router acts as the Wi-Fi transmitter (generating continuous traffic via pings/beacons), while the ESP32-S3 acts as the CSI receiver connected to the Mac via USB serial.

---

## 4. Technical Architecture & Roadmap

### Phase 1: macOS RSSI Motion Prototyping (Current Stage)
* **Goal:** Capture live Received Signal Strength Indicator (RSSI) and noise metrics on macOS to observe multipath fading and detect basic room movement before the ESP32 arrives.
* **Key Tools / APIs:**
  * `wdutil` (`sudo wdutil info` in Terminal — already tested manually for single snapshots).
  * `pyobjc-framework-CoreWLAN` (`CWWiFiClient.sharedWiFiClient().interface()` -> `.rssiValue()` and `.noiseMeasurement()`) for programmatic polling in Python without `sudo` or text parsing.
* **Constraints:** macOS caches Wi-Fi scan metrics if polled faster than ~2–5 Hz; Signal-to-Noise Ratio (`SNR = RSSI - Noise`) is often cleaner than raw RSSI.

### Phase 2: Digital Signal Processing (DSP) Pipeline (Pre-Hardware)
* **Goal:** Build and validate signal-cleaning functions in Python (`numpy`, `scipy`) using synthetic noisy waveforms first, then swap in real ESP32 CSI data later.
* **Core Concepts to Implement:**
  * **Outlier Removal:** Hampel filter (sliding median window) to remove sudden hardware spikes.
  * **Bandpass Filtering:** Butterworth filter (`scipy.signal.butter` + `filtfilt`) to isolate human motion frequencies (~0.1–5 Hz) from high-frequency radio static.
  * **Frequency Analysis:** Fast Fourier Transform (`numpy.fft.rfft`) to inspect periodic motion (e.g., walking cadence, breathing).
  * **CSI Complex Conversion:** Converting raw I/Q complex numbers ($a + bi$) across ~52–64 OFDM subcarriers into Amplitude ($\sqrt{a^2 + b^2}$) and Phase ($rctan2(b, a)$).
  * **Phase Sanitization:** Phase unwrapping (`np.unwrap`) and linear detrending to remove carrier frequency offset / clock drift between router and receiver.

### Phase 3: Synchronized Ground-Truth Labeling Pipeline (Pre-Hardware)
* **Goal:** Build a camera-based auto-labeling recorder to generate training targets for the neural network.
* **Key Tools:** `opencv-python` (webcam capture) + `mediapipe` (Pose Landmarker for 2D/3D human skeleton keypoints).
* **Synchronization Strategy:**
  * Log monotonic nanosecond timestamps (`time.time_ns()`) alongside every sensor packet and video frame.
  * Build alignment/resampling logic (`scipy.interpolate.interp1d` or nearest-neighbor timestamp matching) to pair irregular Wi-Fi packet streams (~50–100 Hz) with ~30 FPS video frames.

### Phase 4: ESP32-S3 Firmware & CSI Capture (Upon Hardware Arrival)
* **Toolchain:** Espressif **ESP-IDF** (C/C++) or **PlatformIO**.
* **Implementation Notes:**
  * Enable CSI callbacks in ESP-IDF Wi-Fi configuration to extract per-subcarrier complex channel data.
  * Stream timestamped CSI packets over USB serial to Python.
  * Maintain active packet flow (e.g., continuous ICMP `ping` to the router at 50–100 Hz) so CSI updates continuously rather than waiting on sparse router beacons.

### Phase 5: Neural Network Training
* **Goal:** Train a model (e.g., 1D-CNN, LSTM, or Transformer in PyTorch) mapping windowed, cleaned CSI amplitude/phase tensors to MediaPipe skeleton keypoints.
* **Dataset Consideration:** Single-room training works for room-specific validation; multi-room/multi-layout collection is required later for spatial generalization across different wall materials and furniture layouts.

---

## 5. Current Project Status
* **Completed:**
  * Conceptual study of EM propagation, wavelength vs. penetration, OFDM subcarriers, and CSI vs. RSSI.
  * Git repository initialized with project folder structure and initial commit pushed.
  * Verified manual RSSI readout on macOS via `wdutil`.
* **Next Planned Action (Next Coding Block):**
  * Implement a live Python RSSI/SNR polling loop on macOS using `CoreWLAN` and visualize real-time fluctuations caused by movement/multipath interference.
