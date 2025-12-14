import tensorflow as tf

# Load your trained model
model = tf.keras.models.load_model("plantcity_model_final.h5")

# Convert to TFLite format
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the converted model
with open("plantcity_model_final.tflite", "wb") as f:
    f.write(tflite_model)
