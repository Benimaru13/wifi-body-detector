import cv2
import mediapipe as mp
import time
from mediapipe.tasks import python 
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
import numpy as np
import socket
import threading
from pathlib import Path

# Paths for the CSI capture and the saved pose session.
project_root = Path(__file__).resolve().parent.parent
csi_file_path = (
    project_root
    / "data"
    / "csi_data.csv"
)
calib_csi_path = project_root / "data" / "calibration" / "empty.csv"
calib_stand_csi_path = project_root / "data" / "calibration" / "stand_still.csv"
model_path = project_root / "models" / "pose_landmarker_lite.task"
image_height = 600
image_width = 800

pose_frames = []
pose_timestamps = []

pose_session_path = project_root / "data" / "pose_session.npz"
calib_pose_path = project_root / "data" / "calibration" / "empty.npz"
calib_stand_pose_path = project_root / "data" / "calibration" / "stand_still.npz"

# Collect CSI packets on a separate thread while the camera is recording.
# Monotonic millisecond timestamps let CSI packets and pose frames be aligned.
is_recording = True
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))
sock.settimeout(0.5)


def csi_listener(recording_start_time):
    with open(calib_stand_csi_path, mode="w", encoding="utf-8") as file:
        while is_recording:
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                if is_recording:
                    raise
                break

            decoded_data = data.decode('utf-8')
            timestamp_ms = time.monotonic_ns() // 1000000
            elapsed_time = timestamp_ms - recording_start_time
            """if (elapsed_time % 1000 ) <= 10:
                print('\a', end='', flush=True) # small beep every second.
            """
            print(f"This data packet was sent by {addr}")
            print(f" time elasped: {(elapsed_time / 1000):.2f} seconds")

            file.write(f"{timestamp_ms} {decoded_data}")


# Draw Tasks API landmarks and connections on a black canvas so only the
# pose sketch is shown, with green joints and white bones.
def draw_landmarks_on_image(rgb_image, detection_result):
    canvas = np.zeros_like(rgb_image)
    landmark_style = drawing_utils.DrawingSpec(
        color=(0, 255, 0),
        thickness=2,
        circle_radius=3,
    )
    connection_style = drawing_utils.DrawingSpec(color=(255, 255, 255), thickness=2)

    for pose_landmarks in detection_result.pose_landmarks:
        drawing_utils.draw_landmarks(
            image=canvas,
            landmark_list=pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=landmark_style,
            connection_drawing_spec=connection_style,
        )

    return canvas

# VIDEO mode processes each frame synchronously and requires increasing
# timestamps. Disabling segmentation masks avoids work not used by this view.
base_options = python.BaseOptions(model_asset_path=str(model_path))
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    output_segmentation_masks=False,  # Faster for live video
)

cap = cv2.VideoCapture(0)
listener_thread = None

# Detect and sketch each frame with the same Tasks API result; save normalized
# x/y/z landmarks in the existing 33-point format for downstream training.
try:
    with vision.PoseLandmarker.create_from_options(options) as detector:
        start_time = time.monotonic_ns() // 1000000
        listener_thread = threading.Thread(
            target=csi_listener,
            args=(start_time,),
            daemon=True,
        )
        listener_thread.start()

        previous_timestamp_ms = start_time - 1
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            # timestamp = next timestamp or the current time
            timestamp_ms = max(
                time.monotonic_ns() // 1000000,
                previous_timestamp_ms + 1,
            )
            previous_timestamp_ms = timestamp_ms
            result = detector.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks:
                person = result.pose_landmarks[0]
                pose_frames.append(
                    np.array(
                        [[landmark.x, landmark.y, landmark.z] for landmark in person],
                        dtype=np.float32,
                    )
                )
                pose_timestamps.append(timestamp_ms)

            skeleton_rgb = draw_landmarks_on_image(rgb_frame, result)
            skeleton_bgr = cv2.cvtColor(skeleton_rgb, cv2.COLOR_RGB2BGR)
            mirrored_frame = cv2.flip(skeleton_bgr, 1) # mirror the webcam display so that it matches onlooker's view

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

            cv2.imshow("MediaPipe Pose Skeleton Only", mirrored_frame)

            # Press 'q' to stop both the camera and CSI capture.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    is_recording = False
    sock.close()
    if listener_thread is not None:
        listener_thread.join()

    # Keep the saved array shape consistent even when no pose was detected.
    np_pose_frames = (
        np.stack(pose_frames)
        if pose_frames
        else np.empty((0, 33, 3), dtype=np.float32)
    )
    np.savez(
        calib_stand_pose_path,
        timestamps=np.asarray(pose_timestamps, dtype=np.int64),
        landmarks=np_pose_frames,
    )
    cap.release()
    cv2.destroyAllWindows()
