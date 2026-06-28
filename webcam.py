
from datetime import datetime

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


# model loading

print("Loading model...")

model = load_model("models/sign_language_model.keras")

print("Model Loaded Successfully!")

# Class Label
CLASS_LABELS = [
    "A","B","C","D","E","F","G","H","I","J",
    "K","L","M","N","O","P","Q","R","S","T",
    "U","V","W","X","Y","Z"
]

current_hour = datetime.now().hour

if not (18 <= current_hour < 22):
    print("❌ This application works only between 6 PM and 10 PM.")
    exit()


#Opening the webcam

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Webcam started successfully!")

# Displaying the webcam feed

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame.")
        break

    # Resize frame for model
    img = cv2.resize(frame, (128, 128))

    # Convert BGR (OpenCV) to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Convert to array
    img = image.img_to_array(img)

    # Normalize
    img = img / 255.0

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img, verbose=0)

    predicted_index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    label = CLASS_LABELS[predicted_index]

    # Display prediction on webcam
    cv2.putText(
        frame,
        f"{label} ({confidence*100:.2f}%)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Sign Language Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()