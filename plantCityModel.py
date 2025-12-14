import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

# ✅ Set dataset path
base_dir = r"D:\fypdataset\PlantCity A Comprehensive Image Based on Multi Cro"
train_dir = os.path.join(base_dir, "train")
test_dir = os.path.join(base_dir, "test")

# ✅ Image settings
img_height, img_width = 224, 224
batch_size = 32

# ✅ Load training data
train_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=True,
    seed=42
)

# Automatically get number of classes
class_indices = train_generator.class_indices
num_classes = len(class_indices)

# ✅ Load test data without forcing class list
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False,
    seed=42
)

# ✅ Build CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 3)),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# ✅ Save best model during training
checkpoint_path = "plantcity_model_best.h5"
checkpoint = ModelCheckpoint(
    checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1
)

# ✅ Train the model
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=test_generator,
    callbacks=[checkpoint]
)

# ✅ Save final model
model.save("plantcity_model_final.h5")

# ✅ Save class labels for later prediction
import json
with open("class_labels.json", "w") as f:
    json.dump(class_indices, f)

print("\n✅ Model training complete and saved as 'plantcity_model_best.h5' and 'plantcity_model_final.h5'")
