# Project Handover: Wi-Fi Through-Wall Sensing & Pose Estimation

## 1. Project Overview & Goals
* **Objective:** Build an end-to-end Wi-Fi sensing pipeline capable of detecting motion and estimating 2D/3D human body poses behind solid walls using off-the-shelf Wi-Fi signals (Channel State Information / CSI) and machine learning, using camera-derived MediaPipe keypoints as training ground truth.
* **Motivations:**
  1. Explore applied radio physics, digital signal processing (DSP), and embedded hardware (ESP32-S3 microcontrollers).
  2. Develop a strong, original engineering portfolio/resume project.
  3. Build deep technical intuition from first principles.
* **Core Engineering Strategy (Vertical Slice First):** Instead of perfecting each technical layer in isolation (horizontal build), build the **lightest possible end-to-end vertical slice** first, then iteratively upgrade each block. **Vertical Slice 1–3 are now closed end-to-end on real hardware** (`Real ESP32-S3 Wireless CSI + Synchronized MediaPipe Webcam -> Sanitized Amplitude & Phase Features -> 1D CNN Pose Regressor -> First Trained Model`).

---

## 2. Strict AI Assistance Rules (CRITICAL)
**Read carefully before responding to the user:**
* **NO Code Generation / Copy-Paste Solutions:** Do **not** write complete scripts, boilerplate implementations, or solve coding problems for the user.
* **NO Existing Project Templates:** Do **not** direct the user to copy architectures or code from existing Wi-Fi CSI repos.
* **Role of AI:** Act strictly as a **conceptual guide, Socratic mentor, and technical reference**.
  * Explain underlying physics, math, and signal-processing concepts clearly.
  * Point the user toward official documentation, standard libraries, hardware specs, and search terms.
  * Help debug conceptual misunderstandings when the user hits a wall, letting them write, test, fail, and iterate on all code independently.
  * **Anti-Rabbit-Hole Guardrail:** When the user finishes validating a DSP or ML step, prompt them to connect it to the next vertical stage rather than over-optimizing a single component in isolation.

---

## 3. Environment, Skill Profile & Hardware Context
* **Development Machine:** macOS laptop (`.wifivenv` Python virtual environment).
* **Skill Profile:**
  * ~2 years of Python fundamentals (comfortable structuring modular multi-file pipelines).
  * Solid practical grasp of NumPy broadcasting, complex arrays (`real + 1j * imag`), `scipy.signal`, and `matplotlib` heatmaps/spectrograms.
  * Foundational working knowledge of PyTorch (`Dataset`, `DataLoader`, `nn.Conv1d`, `nn.MSELoss`, training/validation loops).
* **Hardware Setup (Active & Operational):**
  * **Transmitter (TX):** Home 2.4 GHz Wi-Fi router.
  * **Receiver (RX):** **ESP32-S3-DevKitC-1** running custom **ESP-IDF / PlatformIO** firmware (`firmware/esp32-s3_csi_data_collection/`).
  * **Wireless Transport:** The ESP32-S3 is powered independently via a wall outlet at a fixed room position, self-pings the router at `~100 Hz` (`esp_ping_new_session`), captures 64-subcarrier Legacy LTF (`LLTF`) CSI frames (`128` signed `int8` `[Imag, Real]` bytes), and streams formatted UDP packets over Wi-Fi directly to the MacBook on port `5005`.
  * **Vision Teacher:** MacBook built-in webcam running `opencv-python` + `mediapipe` (`PoseLandmarker` in `LIVE_STREAM` mode with `pose_landmarker_lite.task`).

---

## 4. Current Project Status (What Is Completed & Verified)

### Completed Milestones
1. **Milestone 0 & Vertical Slice 1A/1B (Synthetic Foundations):**
   * Validated macOS RSSI (`wdutil`) and built 1D/2D synthetic multipath CSI generators (`H_clean`, clock tilt `eps`/`beta`, thermal noise, packet spikes) alongside 1D FFT (`rfft`) intuition.
2. **Vertical Slice 3 (Real ESP32-S3 Wireless Hardware Pipeline — DONE):**
   * Built modular ESP-IDF firmware (`wifi_connect.h`, `wifi_connect.c`, `udp_connect.c`, `secrets.h`) on `ESP32-S3-DevKitC-1`.
   * Configured `menuconfig` for Wi-Fi CSI (`LLTF` enabled, `128` bytes = `64` complex subcarriers), fixed `first_word_invalid` handling, and streamed timestamped CSI rows wirelessly via BSD UDP sockets (`lwip/sockets.h`) at `~100 Hz`.
3. **Vertical Slice 1C (Real-Hardware DSP & Feature Extraction — DONE):**
   * Parsed raw `[Imag, Real]` integer arrays into complex matrices, discarded `first_word_invalid != 0` rows, and sliced out the `12` zeroed guard/DC null subcarriers (`cplx[1:26]` + `cplx[37:64]`) to obtain clean **`(52, num_packets)`** complex channel matrices.
   * **Amplitude Branch:** Extracted `np.abs(H)` and filtered across time (`axis=1`) with a 2D **Hampel outlier filter** and **Butterworth bandpass filter (`0.3–10 Hz`)**.
   * **Phase Branch:** Extracted `np.angle(H)`, unwrapped across subcarriers (`np.unwrap(..., axis=0)`), applied **per-packet linear phase detrending** (`np.polyfit` across subcarrier indices `k` to remove per-packet SFO slope and CFO offset), and smoothed across time (`axis=1`) with the 2D Hampel + Butterworth bandpass filters.
   * Verified motion signatures visually via 2D `pcolormesh` heatmaps and `scipy.signal.stft` spectrograms.
4. **Vertical Slice 2 (Synchronized Dual-Recorder — DONE):**
   * Built multi-threaded recorder (`dual_recorder.py`) capturing `~100 Hz` UDP CSI packets (`csi_data.csv`) and `~30 FPS` MediaPipe 33-landmark `(x, y, z)` skeletons (`pose_session.npz`) onto a unified `time.monotonic_ns() // 1_000_000` millisecond clock.
5. **Vertical Slice 1D / First Real-Data PyTorch Model (DONE):**
   * Built `WifiDataset` and `build_data_windows()` (`ml/dataset.py`): z-score normalized stacked `[Amplitude; Sanitized Phase]` features (`104` channels), sliced `100`-step (`1.0 s`) sliding windows with `stride = 10` (`0.1 s`), and aligned each window's end timestamp to the nearest MediaPipe `(33, 3)` skeleton (`(99,)` target vector).
   * Built a 3-layer 1D CNN (`ml/model.py`: `Conv1d(104->16->32->32)` + `AdaptiveAvgPool1d(4)` + `Linear(128, 99)`) and trained it (`ml/train.py`) with `nn.MSELoss()` and `Adam` on a chronological 80/20 train/validation split, achieving **`Val RMSE ≈ 0.0457`**.

---

## 5. Immediate Next Steps (Vertical Slice 4 — Validation, Generalization & Through-Wall Scaling)
1. **Repo Hygiene & Public Release Readiness (Immediate):**
   * Ensure `secrets.h` (Wi-Fi SSID/password/IPs), `.pio/` build artifacts, `.wifivenv/`, and raw personal `data/` captures are strictly listed in `.gitignore` and untracked before switching the GitHub repository to public.
   * Consolidate folder layout cleanly (`firmware/`, `src/capture/`, `src/dsp/`, `src/ml/`, `models/`, `docs/`).
2. **Qualitative Skeleton Visualization & Inference Check (`ml/evaluate.py`):**
   * Save trained model weights (`torch.save(model.state_dict(), ...)`).
   * Plot predicted `(33, 3)` skeletons (`(x, 1 - y)`) side-by-side against MediaPipe ground-truth skeletons on held-out validation windows to verify dynamic limb tracking (ensuring the model tracks real hand/arm trajectories rather than predicting a static mean pose).
3. **Multi-Session Dataset Expansion & Cross-Session Generalization:**
   * Record multiple 2–5 minute sessions with the ESP32-S3 positioned `1.5–2.5 m` away (avoiding near-field saturation), covering distinct poses/gestures (standing still, left/right arm waves, squats, walking).
   * Train across multiple sessions and evaluate on a **completely unseen recording session** (`session_test`), saving `train_mean` and `train_std` from the training split only to prevent data leakage.
4. **Through-Wall Experimentation & Architecture Upgrade:**
   * Collect paired CSI + MediaPipe sessions with the ESP32-S3 placed **behind a solid interior wall** (using a long USB power cable or wall outlet on the opposite side while the webcam records the subject).
   * Experiment with spatio-temporal upgrades (e.g., `Conv1d` + `GRU`/`LSTM` or bone-length / kinematic loss weighting) and build a live sliding-window inference visualizer (`collections.deque(maxlen=100)`).

---

## 6. Physics & Signal Processing Reference (Real ESP32-S3 Pipeline)
* **Hardware Complex Channel Model:**
  $$H(t,k)=\Big(A_{\text{static}}e^{-j2\pi f_{k}\tau _{0}}+A_{\text{human}}e^{-j2\pi f_{k}\tau _{\text{human}}(t)}\Big)\cdot e^{-j(2\pi \Delta f_{k}\epsilon _{t}+\beta _{t})}+\text{Noise}$$
* **ESP32-S3 LLTF Buffer Layout (`128` bytes = `64` subcarriers):**
  * Each pair `[buf[2i], buf[2i+1]]` encodes `[Imaginary, Real]` (`int8`).
  * Index `0` and indices `26..36` are zeroed guard/DC null subcarriers; indices `1..25` and `37..63` yield the **`52` active OFDM subcarriers** ($k \in [-26, 26], k \neq 0$).
* **Sanitization Pipeline:**
  * **Amplitude:** $|H(t, k)| \rightarrow \text{Hampel}(t) \rightarrow \text{Butterworth}_{0.3\text{–}10\text{ Hz}}(t)$
  * **Phase:** $\angle H(t, k) \rightarrow \text{unwrap}_k \rightarrow \text{linear detrend}_k (m_t k + b_t) \rightarrow \text{Hampel}(t) \rightarrow \text{Butterworth}_{0.3\text{–}10\text{ Hz}}(t)$
