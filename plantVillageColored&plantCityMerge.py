import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint
import json

# ✅ Dataset base path (class folders directly inside)
base_dir = r"D:\fypdataset\PlantVillage-Color Images - Copy"

# ✅ Image settings
img_height, img_width = 224, 224
batch_size = 32
validation_split = 0.2

# ✅ Data generators
datagen = ImageDataGenerator(rescale=1./255, validation_split=validation_split)

train_generator = datagen.flow_from_directory(
    base_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    seed=42
)

val_generator = datagen.flow_from_directory(
    base_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    seed=42
)

# ✅ Get number of classes
class_indices = train_generator.class_indices
num_classes = len(class_indices)

# ✅ Load MobileNetV2 (pretrained)
base_model = MobileNetV2(input_shape=(img_height, img_width, 3),
                         include_top=False,
                         weights='imagenet')

# ✅ Freeze base model layers
base_model.trainable = False

# ✅ Add custom classifier on top
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# ✅ Compile model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# ✅ Save best model during training
checkpoint_path = "mobilenetv2_plantvillage(colored)&plantcit_best.h5"
checkpoint = ModelCheckpoint(
    checkpoint_path,
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# ✅ Train the model
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator,
    callbacks=[checkpoint]
)

# ✅ Save final model
model.save("mobilenetv2_plantvillage(colored)&plantcit_final.h5")

# ✅ Save class labels
with open("mobilenetv2_plantvillage(colored)&plantcit_class_labels.json", "w") as f:
    json.dump(class_indices, f)

print("\n✅ Training complete! Best model saved as 'mobilenetv2_plantvillage(colored)&plantcit_best.h5'")
