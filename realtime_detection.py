import cv2
import tensorflow as tf
import numpy as np

# Load model
model = tf.keras.models.load_model("plant_disease_model.h5")

# Update these if order printed during training is different
classes = [
"Tomato___Bacterial_spot",
"Tomato___Early_blight",
"Tomato___Late_blight",
"Tomato___Leaf_Mold",
"Tomato___Septoria_leaf_spot",
"Tomato___healthy"
]


# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not detected")
    exit()

print("Press Q to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for prediction
    img = cv2.resize(frame, (128,128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    # Show only if confidence > 80%
    if confidence > 0.80:
        label = f"{classes[class_index]} ({confidence*100:.2f}%)"
    else:
        label = "Detecting..."

    cv2.putText(frame, label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,0), 2)

    cv2.imshow("Plant Disease Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
