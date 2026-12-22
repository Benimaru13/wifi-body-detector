# Project Handover: Wi-Fi Through-Wall Sensing & Pose Estimation

## 1. Project Overview & Goals
* **Objective:** Build an end-to-end Wi-Fi sensing pipeline capable of detecting motion and estimating 2D/3D human body poses behind solid walls using off-the-shelf Wi-Fi signals (Channel State Information / CSI) and machine learning, using camera-derived MediaPipe keypoints as training ground truth.
* **Motivations:**
  1. Explore applied radio physics, digital signal processing (DSP), and embedded hardware (microcontrollers).
  2. Develop a strong, original engineering portfolio/resume project.
  3. Build deep technical intuition from first principles.
* **Core Engineering Strategy (Vertical Slice First):** Instead of perfecting each technical layer in isolation (horizontal build), build the **lightest possible end-to-end vertical slice** first (`synthetic multi-subcarrier CSI -> sanitized feature window -> tiny neural network -> moving stick-figure keypoint plot`). Once the full loop works, iteratively upgrade each block (`richer synthetic physics -> real webcam MediaPipe labels -> live ESP32-S3 CSI -> full 33-keypoint pose model`).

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
* **Development Machine:** macOS laptop.
* **Skill Profile:**
  * ~2 years of Python fundamentals (comfortable writing basic functions and structuring scripts).
  * Beginner with NumPy (comfortable with array creation, `linspace`, basic slicing/manipulation).
  * New to PyTorch and DSP (learns best by reading conceptual intuition first, then implementing from scratch).
* **Current Hardware Available:** Home Wi-Fi router + macOS laptop (used for Milestone 0 RSSI prototyping and Pre-Hardware Vertical Slice development).
* **Incoming Hardware:** **ESP32-S3** microcontroller development board (in transit; ~10 days arrival window).
* **Planned Physical Setup:** Home router acts as the Wi-Fi transmitter (generating continuous traffic via ICMP pings/beacons), while the ESP32-S3 acts as the CSI receiver connected to the Mac via USB serial.

---

## 4. Technical Architecture & Vertical Roadmap

### Milestone 0: macOS RSSI Motion Prototyping (Optional Parallel Warmup)
* **Goal:** Capture live Received Signal Strength Indicator (RSSI) and noise metrics on macOS to observe multipath fading and basic room movement before the ESP32-S3 arrives.
* **Key Tools / APIs:**
  * `wdutil` (`sudo wdutil info` in Terminal — already tested manually for single snapshots).
  * `pyobjc-framework-CoreWLAN` (`CWWiFiClient.sharedWiFiClient().interface()` -> `.rssiValue()` and `.noiseMeasurement()`) for programmatic polling in Python without `sudo` or text parsing.
* **Constraints:** macOS caches Wi-Fi scan metrics if polled faster than ~2–5 Hz; Signal-to-Noise Ratio (`SNR = RSSI - Noise`) is cleaner than raw RSSI. *(Keep this lightweight—do not let RSSI polling delay the CSI vertical slice.)*

---

### Vertical Slice 1: Toy End-to-End Loop (Synthetic CSI -> 1–3 Keypoint Stick Figure)
* **Goal:** Close the full data-to-skeleton loop on synthetic data so tensor shapes, sliding windows, and PyTorch training are proven end-to-end before touching real hardware.
* **Step 1A — Finish Current 1D FFT & Time-Frequency Intuition:**
  * Complete the `numpy.fft.rfft` spectrum plot on the existing 1D filtered wave (`Hampel` + `Butterworth`) to verify the motion frequency peak.
  * Understand why a single whole-clip FFT loses *timing* information, motivating sliding windows / Short-Time Fourier Transform (`scipy.signal.stft`).
* **Step 1B — Upgrade Synthetic Generator to 2D Multi-Subcarrier CSI `(time, subcarriers)`:**
  * Expand from a 1D wave to a complex matrix $H(t, k)$ across ~52 OFDM subcarriers ($k \in [-26, 26], k \neq 0$) using the multipath + hardware clock offset physics model (Section 6).
  * Drive the dynamic reflection distance $d_{\text{human}}(t)$ from a simple synthetic 2D coordinate trajectory (e.g., a 1-joint waving hand or 3-joint stick figure `[x(t), y(t)]`) so paired `(CSI, keypoint)` ground truth exists automatically.
* **Step 1C — Complex Feature Extraction & Phase Sanitization:**
  * Convert raw I/Q complex numbers ($a + bi$) into **Amplitude** ($\sqrt{a^2 + b^2}$) and **Phase** ($\arctan2(b, a)$).
  * Implement phase unwrapping (`np.unwrap`) and linear detrending across subcarriers to remove packet-level clock timing/phase offsets ($\epsilon_t, \beta_t$).
  * Apply existing Hampel and Butterworth filtering (`scipy.signal.butter` + `filtfilt`, ~0.1–5 Hz or 0.3–10 Hz) across time windows and stack cleaned Amplitude + Sanitized Phase (or STFT spectrogram bins) into fixed-length sliding windows `(window_steps, features)`.
* **Step 1D — Minimal PyTorch Pose Regressor & Visual Check:**
  * Build a minimal `torch.utils.data.Dataset` and lightweight regressor (`nn.Conv1d` or small MLP) mapping a CSI window to target `[x, y]` keypoint coordinates using `nn.MSELoss`.
  * Plot predicted vs. true stick-figure coordinates side by side in Matplotlib to validate end-to-end learning.

---

### Vertical Slice 2: Real Vision Teacher + Synchronized Recording Pipeline
* **Goal:** Replace synthetic stick-figure targets with real human pose keypoints and verify timestamp alignment logic before the ESP32-S3 arrives.
* **Step 2A — MediaPipe Teacher Extractor:**
  * Use `opencv-python` + `mediapipe` (Pose Landmarker) on webcam video to extract `(frames, 33, 3)` normalized 2D/3D skeleton landmarks.
* **Step 2B — Timestamp Alignment & Resampling Engine:**
  * Record monotonic nanosecond timestamps (`time.time_ns()`) alongside every sensor packet and video frame (test with artificial packet jitter/drops on synthetic CSI).
  * Implement interpolation/nearest-neighbor alignment (`scipy.interpolate.interp1d`) to pair irregular ~50–100 Hz CSI packet streams with ~30 FPS video frames.

---

### Vertical Slice 3: Hardware Swap (ESP32-S3 Live CSI Capture)
* **Goal:** Replace the synthetic CSI generator with real USB-serial CSI packets from the ESP32-S3 without changing the downstream DSP or PyTorch interfaces.
* **Toolchain:** Espressif **ESP-IDF** (C/C++) or **PlatformIO**.
* **Implementation Notes:**
  * Enable Wi-Fi CSI callbacks in ESP-IDF Wi-Fi configuration to extract per-subcarrier complex channel data.
  * Stream timestamped CSI packets over USB serial to Python.
  * Maintain active packet flow (e.g., continuous ICMP `ping` to the router at 50–100 Hz) so CSI updates continuously rather than waiting on sparse router beacons.
  * Validate real hardware amplitude/phase sanitization plots against the synthetic benchmarks from Slice 1.

---

### Vertical Slice 4: Scaling & Spatial Generalization
* **Goal:** Scale from coarse single-limb tracking in one room to full 33-keypoint pose estimation and cross-room / behind-wall generalization.
* **Progression:**
  * Collect paired ESP32-S3 CSI + webcam MediaPipe datasets (line-of-sight first, then behind a solid wall).
  * Upgrade model architecture (spatio-temporal CNN-LSTM or Transformer) and evaluate across unseen sessions, furniture layouts, and wall materials to prevent room memorization.

---

## 5. Current Project Status
* **Completed:**
  * Conceptual study of EM propagation, wavelength vs. penetration, OFDM subcarriers, and CSI vs. RSSI.
  * Git repository initialized with project folder structure and initial commit pushed.
  * Verified manual RSSI readout on macOS via `wdutil`.
  * Implemented 1D synthetic noisy waveform generator (human motion frequency + 60 Hz electrical hum + static wall clutter + thermal noise + outlier spikes).
  * Implemented Hampel outlier filter from scratch and Butterworth bandpass filter (`scipy.signal`).
* **In Progress (Immediate Next Step):**
  * Completing the 1D Fourier Transform (`numpy.fft.rfft`) frequency-domain analysis plot on the filtered signal.
* **Next Planned Action (Vertical Pivot):**
  * Immediately after plotting the 1D FFT peak, transition to **Vertical Slice 1B**: generating a 2D multi-subcarrier CSI matrix $H(t, k)$ coupled to a simple moving 2D keypoint trajectory.

---

## 6. Physics Reference for Synthetic CSI $H(t, k)$
For every packet at time $t$ and each subcarrier $k \in [-26, 26]$ ($k \neq 0$), model the complex channel response by summing a static wall path and a dynamic human path, then multiplying by hardware clock errors and adding noise:

$$H(t,k)=\Big(\underbrace{A_{\text{static}}e^{-j2\pi f_{k}\tau _{0}}}_{\text{Walls (0 Hz DC)}}+\underbrace{A_{\text{human}}e^{-j2\pi f_{k}\tau _{\text{human}}(t)}}_{\text{Moving Limb / Body}}\Big)\cdot \underbrace{e^{-j(2\pi \Delta f_{k}\epsilon _{t}+\beta _{t})}}_{\text{ESP32 Clock Error}}+\underbrace{\text{Noise}}_{\text{Gaussian}}$$

1. **Grid Setup:**
   * **Time ($t$):** Create a time vector from `0` to `10` seconds at `100 Hz` (`1,000` packets). *(Bonus: add tiny random jitter to $t$ to test Slice 2 resampling.)*
   * **Subcarriers ($k$):** Create an array of `52` subcarrier indices from `-26` to `+26` (skipping `0`). Each subcarrier has a slightly different radio frequency:
     $$f_k = 2.412\text{ GHz} + (k \times 312.5\text{ kHz})$$

2. **Static Clutter + Moving Body (Multipath):**
   * Radio waves arrive via multiple paths, and each path delays the wave by $\tau = \frac{\text{distance}}{c}$ (where $c = 3 \times 10^8\text{ m/s}$ is the speed of light).
   * **Static Path:** Fixed wall bounce distance $d_0 = 4.0\text{ m}$ with strong amplitude $A_{\text{static}} = 10.0$.
   * **Dynamic Path:** Distance $d_{\text{human}}(t)$ derived from the synthetic 2D keypoint position (e.g., $d_{\text{human}}(t) = 2.5 + 0.05\sin(2\pi \cdot 2 \cdot t)$ at $f_{\text{motion}} = 2\text{ Hz}$), with weaker amplitude $A_{\text{human}} = 0.8$ sitting realistically buried under the static wall reflection.
   * **Check:** Plotting $|H(t, k)|$ before filtering shows the 2 Hz ripple riding on top of a 10.0 DC offset.

3. **Injecting Realistic Hardware & Environment Corruption:**
   * **ESP32 Clock Offset (Phase Tilt):** For every packet $t$, pick a random timing offset $\epsilon_t$ and phase offset $\beta_t$, rotating phase linearly across subcarriers ($e^{-j(k \cdot \epsilon_t + \beta_t)}$). Without phase sanitization, the phase plot looks like random vertical stripes.
   * **60 Hz Electrical Hum & Thermal Noise:** Add a weak 60 Hz sine wave plus complex Gaussian noise (`randn + 1j * randn`) to every cell.
   * **Random Packet Spikes:** Randomly multiply 2 or 3 packets by `5.0` to test the Hampel outlier filter.

4. **Visual Validation Checkpoints:**
   * **After Phase Sanitization:** Plotting the phase of subcarrier $k = 10$ over time resolves from random vertical stripes into a smooth 2 Hz sine wave.
   * **After Bandpass Filtering (0.3–10 Hz):** The 10.0 DC baseline and 60 Hz electrical buzz disappear, leaving a clean wave centered strictly around 0.
   * **After FFT / STFT:** The spectrogram shows a bright horizontal energy ridge right at 2 Hz (with zero energy at 0 Hz or 60 Hz).
