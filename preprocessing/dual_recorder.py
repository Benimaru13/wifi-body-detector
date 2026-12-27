import cv2
import mediapipe as mp
import time
from mediapipe.tasks import python 
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles
import numpy as np

model_path = "models/pose_landmarker_lite.task"

# Store the latest detection result from the async callback
latest_result = None

def save_result(result: vision.PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    latest_result = result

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
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM,
    result_callback=save_result,
    output_segmentation_masks=False,  # Faster for live video
)

# STEP 2: Open your webcam and run detection frame by frame
cap = cv2.VideoCapture(0)
with vision.PoseLandmarker.create_from_options(options) as detector:
    # start the camera feed
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # OpenCV reads BGR; MediaPipe expects RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame) # feed frame as an image that the pose model can understand 

        # Send frame asynchronously with a strictly increasing timestamp (ms)
        timestamp_ms = int(time.monotonic() * 1000)
        detector.detect_async(mp_image, timestamp_ms)

        # Draw the latest landmarks on the current frame if available
        if latest_result is not None:
            annotated_rgb = draw_landmarks_on_image(rgb_frame, latest_result)
            display_frame = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        else:
            display_frame = frame

        # mirror frame to match observer's perspective
        mirrored_frame = cv2.flip(display_frame, 1)
        cv2.imshow("Pose Landmarker", mirrored_frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()