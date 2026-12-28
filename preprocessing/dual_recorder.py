import cv2
import mediapipe as mp
import time
from mediapipe.tasks import python 
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles
import numpy as np
import socket
import threading
from pathlib import Path

# Chibueze Benneth 


# Path to CSI data .csv and pose session .npz
project_root = Path(__file__).resolve().parent.parent
csi_file_path = (
    project_root
    / "data"
    / "csi_data.csv"
)
model_path = project_root / "models" / "pose_landmarker_lite.task"
image_height = 600
image_width = 800

# Store the latest detection result from the async callback
latest_result = None
pose_frames = []
pose_timestamps = []


pose_session_path = project_root / "data" / "pose_session.npz"

# COLLECTING CSI DATA FROM THE ESP 32 UDP FEED
is_recording = True
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))

def csi_listener(recording_start_time):
    with open(csi_file_path, mode="w", encoding="utf-8") as file:
        while is_recording:
            try:
                data, addr = sock.recvfrom(4096)
            except:
                sock.settimeout(0.5)
            decoded_data = data.decode('utf-8')
            mac_time_ms = int(time.monotonic_ns() // 1000000)
            elasped_time = mac_time_ms - recording_start_time

            print(f"This data packet was sent by {addr}")
            print(f"{elasped_time}")

            file.write(f"{elasped_time} {decoded_data}")


def save_result(result: vision.PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    if not result.pose_landmarks: 
        return

    latest_result = result
    person = result.pose_landmarks[0]
    frame_kps =  np.array([[lm.x, lm.y, lm.z] for lm in person], dtype=np.float32)
    pose_frames.append(frame_kps)
    pose_timestamps.append(timestamp_ms)
    # landmarks_33x3 = result.pose_landmarks

# function to draw the landmarks on video feed
def draw_landmarks_on_image(rgb_image, detection_result):
  pose_landmarks_list = detection_result.pose_landmarks
  annotated_image = np.copy(rgb_image)

  pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
  pose_connection_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)

  for pose_landmarks in pose_landmarks_list:
    drawing_utils.draw_landmarks(
        image=annotated_image,
        landmark_list=pose_landmarks,
        connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
        landmark_drawing_spec=pose_landmark_style,
        connection_drawing_spec=pose_connection_style)

  return annotated_image

# STEP 1: Create a PoseLandmarker object configured for LIVE_STREAM
base_options = python.BaseOptions(model_asset_path=str(model_path))
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM,
    result_callback=save_result,
    output_segmentation_masks=False,  # Faster for live video
)

# STEP 2: Open your webcam and run detection frame by frame as well as udp live feed
cap = cv2.VideoCapture(0)
try: 
    with vision.PoseLandmarker.create_from_options(options) as detector:
        # start synchronous UDP feed
        start_time = time.monotonic_ns() // 1000000
        threading.Thread(target=csi_listener, args=(start_time,) , daemon=True).start()

        # start the camera feed
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # OpenCV reads BGR; MediaPipe expects RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame) # feed frame as an image that the pose model can understand 

            # Send frame asynchronously with a strictly increasing timestamp (ms)
            timestamp_ms = int(time.monotonic_ns() // 1000000)
            detector.detect_async(mp_image, timestamp_ms)

            # Draw the latest landmarks on the current frame if available
            if latest_result is not None:
                annotated_rgb = draw_landmarks_on_image(rgb_frame, latest_result)
                display_frame = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
            else:
                display_frame = frame

            # mirror frame to match observer's perspective
            mirrored_frame = cv2.flip(display_frame, 1)
            elapsed_seconds = float( timestamp_ms - start_time) / 1000

            # Overlay elasped time on video feed
            cv2.putText(
                mirrored_frame,
                f"Time: {elapsed_seconds:.2f} s",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.5,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Pose Landmarker", mirrored_frame)

            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
except Exception as e:
    print(f"Dual capture failed: {e}")
finally:
    is_recording = False
    np_pose_frames = np.stack(pose_frames)
    np.savez(pose_session_path, timestamps=pose_timestamps, landmarks=np_pose_frames)
    cap.release()
    cv2.destroyAllWindows()
