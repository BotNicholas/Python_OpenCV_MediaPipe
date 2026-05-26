import cv2
import mediapipe as mp
import math
import pyautogui as pag
import pyvirtualcam as vc

# Mesh gives us 468 face points
# These are Eyes points
# RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
# LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

BLINK_RATIO_THRESHOLD = 5.0
# BLINK_RATIO_THRESHOLD = 8.0

BUTTON_TO_PRESS='g'

blink_count = 0
eye_closed = False

mp_face_mesh = mp.solutions.face_mesh

def distance(p1, p2):
    return math.dist(p1, p2)

# points are normalised -> 0 == left/top, 1 == right/bottom, 0.5 - middle.
# to denormalize we multiply x & y by image width and height
def get_point(landmarks, index, w, h):
    return int(landmarks[index].x * w), int(landmarks[index].y * h)

# Here to determine blinks we use EAR (Eye Aspect Ratio) -
# ratio of eye height to eye width
# When eye is open eye height is normal, when it's closed its height get's lower
def blink_ratio(landmarks, w, h):
    # Right Eye
    rh_right = get_point(landmarks, 33, w, h)
    rh_left = get_point(landmarks, 133, w, h)
    rv_top = get_point(landmarks, 159, w, h)
    rv_bottom = get_point(landmarks, 145, w, h)

    # Left Eye
    lh_right = get_point(landmarks, 362, w, h)
    lh_left = get_point(landmarks, 263, w, h)
    lv_top = get_point(landmarks, 386, w, h)
    lv_bottom = get_point(landmarks, 374, w, h)

    rh_distance = distance(rh_left, rh_right)
    rv_distance = distance(rv_top, rv_bottom)

    lh_distance = distance(lh_left, lh_right)
    lv_distance = distance(lv_top, lv_bottom)

    # preventing Zero Devision
    if rv_distance == 0 or lv_distance == 0:
        return None

    # Let's say the eye is open (w - 60, h - 15) -> 60 / 15 = 4 -> ratio is small
    # When the eye is closed (w - 60, h - 3) -> 60 / 3 = 20 -> ratio is heigh
    right_ratio = rh_distance / rv_distance
    left_ratio = lh_distance / lv_distance

    # Here we get the middle ratio
    return (right_ratio + left_ratio) / 2

cap = cv2.VideoCapture(0)

# Virtual camera settings - needed for video calls
width = 1280
height = 720
fps = 30

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

with vc.Camera(width=width, height=height, fps=fps) as cam:
    while True:
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            ratio = blink_ratio(landmarks, w, h)

            if ratio is not None:
                if ratio > BLINK_RATIO_THRESHOLD:
                    eye_closed = True
                else:
                    if eye_closed:
                        pag.press(BUTTON_TO_PRESS)
                        blink_count += 1
                        eye_closed = False

                cv2.putText(frame, f"Ratio: {ratio:.2f}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(frame, f"Blinks: {blink_count}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Blink Detection", frame)

        output = cv2.resize(frame, (width, height))
        output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

        cam.send(output_rgb)
        cam.sleep_until_next_frame()

        if cv2.waitKey(1) == ord("q"):
            break

cap.release()
face_mesh.close()
cv2.destroyAllWindows()