import cv2
import tensorflow as tf
import numpy as np


model = tf.keras.models.load_model("mask_detector.h5")


IMG_SIZE = (150, 150)


cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:

        label = None
        color = None

        face_img = rgb_frame[y:y+h, x:x+w]
        face_resized = cv2.resize(face_img, IMG_SIZE)
        face_resized = np.expand_dims(face_resized, axis=0) / 255.0

        prediction = model.predict(face_resized, verbose=0)[0][0]

        if prediction > 0.7:
            label = "Without Mask"
            color = (0, 0, 255)
        elif prediction < 0.3:
            label = "With Mask"
            color = (0, 255, 0)


        if label is not None:
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Mask Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
