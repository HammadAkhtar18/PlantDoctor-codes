import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# 🔹 Dataset path (Windows local path)
dataset_path = r"D:\fypdataset\plant village dataset labeleld(claude)\PlantVillage Dataset (Labeled)\Color Images"

# 🔹 Step 1: Check if dataset path exists and has subfolders
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"❌ Dataset path not found: {dataset_path}")
else:
    classes = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    if not classes:
        raise ValueError(f"❌ No class folders found in: {dataset_path}")
    print(f"✅ Found dataset path: {dataset_path}")
    print(f"📂 Classes detected: {classes}")

# 🔹 Step 2: Parameters
img_height, img_width = 224, 224
batch_size = 32
epochs = 10

# 🔹 Step 3: Data Generators (with augmentation)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train_gen = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# 🔹 Step 4: Load MobileNetV2 base
base_model = MobileNetV2(input_shape=(img_height, img_width, 3),
                         include_top=False,
                         weights='imagenet')
base_model.trainable = False  # Freeze base

# 🔹 Step 5: Add custom classifier
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(train_gen.num_classes, activation='softmax')
])

# 🔹 Step 6: Compile model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 🔹 Step 7: Train the model
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs
)

# 🔹 Step 8: Save model locally
model.save("plantvillage_mobilenetv2.h5")  # Saves in current working directory

# 🔹 Step 9: Plot training and validation accuracy
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()
