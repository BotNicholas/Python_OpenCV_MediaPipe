import cv2
import mediapipe as mp

# Here I draw the face mesh

cap = cv2.VideoCapture(0)

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True, # for eye tracking
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def get_landmarks(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    return face_mesh.process(rgb)

def draw_face_mesh(image, results):
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec
            )

while True:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    results = get_landmarks(frame)
    draw_face_mesh(frame, results)

    cv2.imshow("MediaPipe FaceMesh", frame)

    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
face_mesh.close()
cv2.destroyAllWindows()