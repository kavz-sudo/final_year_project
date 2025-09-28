import tensorflow as tf

# Load trained model (.h5)
model = tf.keras.models.load_model("vitamin_deficiency_model_mobilenet.h5")

# Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save as .tflite file
with open("vitamin_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Conversion complete: vitamin_model.tflite created")
