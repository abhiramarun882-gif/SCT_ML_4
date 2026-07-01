import cv2
import mediapipe as mp

from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode
)

# ==========================
# Load Hand Landmarker Model
# ==========================

base_options = BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=RunningMode.IMAGE
)

landmarker = HandLandmarker.create_from_options(options)

# ==========================
# Start Webcam
# ==========================

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect(mp_image)

    gesture = "NO HAND"

    if result.hand_landmarks:

        landmarks = result.hand_landmarks[0]

        # ==========================
        # Draw landmarks
        # ==========================

        for lm in landmarks:
            x = int(lm.x * frame.shape[1])
            y = int(lm.y * frame.shape[0])

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )

        # ==========================
        # Finger States
        # ==========================

        thumb = landmarks[4].x < landmarks[3].x
        index = landmarks[8].y < landmarks[6].y
        middle = landmarks[12].y < landmarks[10].y
        ring = landmarks[16].y < landmarks[14].y
        pinky = landmarks[20].y < landmarks[18].y

        finger_text = (
            f"T:{thumb} "
            f"I:{index} "
            f"M:{middle} "
            f"R:{ring} "
            f"P:{pinky}"
        )

        cv2.putText(
            frame,
            finger_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0,255,0),
            2
        )

        # ==========================
        # Gesture Detection
        # ==========================

        if thumb and index and middle and ring and pinky:
            gesture = "PALM"

        elif not thumb and not index and not middle and not ring and not pinky:
            gesture = "FIST"

        elif not thumb and index and middle and not ring and not pinky:
            gesture = "PEACE"

        elif not thumb and index and not middle and not ring and not pinky:
            gesture = "POINT"

        elif thumb and not index and not middle and not ring and not pinky:
            gesture = "THUMBS UP"

        else:
            gesture = "UNKNOWN"

       

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (20,80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,0,255),
            3
        )

    cv2.imshow(
        "Hand Tracking",
        frame
    )

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
