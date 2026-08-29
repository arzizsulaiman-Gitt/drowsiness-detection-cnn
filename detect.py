import cv2
import numpy as np
import tensorflow as tf
import winsound


model = tf.keras.models.load_model('eye_state_model.h5')
class_names = ['Closed_Eyes', 'Open_Eyes']  

img_size = 64

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

cap = cv2.VideoCapture(0)

closed_frame_count = 0
DROWSY_THRESHOLD = 15  

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    status_text = "No face detected"
    status_color = (0, 255, 255)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray)

        if len(eyes) == 0:
            closed_frame_count += 1
        else:
            eye_predictions = []
            for (ex, ey, ew, eh) in eyes:
                eye_img = roi_color[ey:ey+eh, ex:ex+ew]
                eye_resized = cv2.resize(eye_img, (img_size, img_size))
                eye_normalized = eye_resized / 255.0
                eye_input = np.expand_dims(eye_normalized, axis=0)

                pred = model.predict(eye_input, verbose=0)
                predicted_class = class_names[np.argmax(pred)]
                eye_predictions.append(predicted_class)

                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

            if 'Closed_Eyes' in eye_predictions:
                closed_frame_count += 1
            else:
                closed_frame_count = 0

        if closed_frame_count >= DROWSY_THRESHOLD:
            status_text = "DROWSY! WAKE UP!"
            status_color = (0, 0, 255)
            if closed_frame_count == DROWSY_THRESHOLD:
                winsound.Beep(1000, 500)
        else:
            status_text = "Active"
            status_color = (0, 255, 0)

    cv2.putText(frame, status_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
    cv2.imshow('Drowsiness Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()