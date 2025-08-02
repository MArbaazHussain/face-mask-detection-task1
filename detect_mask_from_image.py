import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Model load karo
model = load_model("mask_detector_model.h5")

# Image load karo
image = cv2.imread("with_mask_4.jpg")  # ← Yahan apni image ka naam likho
image = cv2.resize(image, (100, 100))
image_array = (image) / 255.0
image_array = np.expand_dims(image_array, axis=0)  

# Predict karo
prediction = model.predict(image_array)

# Result dikhana
if prediction[0][0] > 0.5:
    print("No Mask Detected 😷")
else:
    print("Mask Detected ✅")
