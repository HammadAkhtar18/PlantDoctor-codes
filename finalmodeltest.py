import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tkinter import Tk, filedialog
from PIL import Image
import json

# ✅ Load the trained model (same as saved in training script)
model_path = "mobilenetv2_plantvillage(colored)&plantcit_final.h5"
model = load_model(model_path)

# ✅ Load class labels (same JSON as saved in training script)
with open("mobilenetv2_plantvillage(colored)&plantcit_class_labels.json", "r") as f:
    class_indices = json.load(f)

# ✅ Reverse mapping: index → class name
index_to_class = {v: k for k, v in class_indices.items()}

# ✅ Image settings (must match training)
img_height, img_width = 224, 224

# ✅ Confidence threshold
CONFIDENCE_THRESHOLD = 0.7

def predict_image_from_file():
    # Open file dialog to select an image
    Tk().withdraw()
    file_path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )

    if not file_path:
        print("No file selected.")
        return

    # Load and preprocess image
    img = image.load_img(file_path, target_size=(img_height, img_width))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # normalize

    # Predict
    predictions = model.predict(img_array)
    max_confidence = np.max(predictions)

    if max_confidence >= CONFIDENCE_THRESHOLD:
        predicted_class_index = np.argmax(predictions)
        predicted_class_name = index_to_class[predicted_class_index]
        print(f"\n✅ Prediction: {predicted_class_name} "
              f"(Confidence: {max_confidence:.2f})")
    else:
        print(f"\n⚠️ Low confidence ({max_confidence:.2f}), image not recognized.")

if __name__ == "__main__":
    predict_image_from_file()
