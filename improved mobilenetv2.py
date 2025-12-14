import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam

# ✅ Dataset path (folders = classes)
base_dir = r"D:\fypdataset\PlantVillage-Color Images - Copy"

# ✅ Image & training settings
img_height, img_width = 224, 224
batch_size = 32
validation_split = 0.2
seed = 42

# ✅ Strong data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=validation_split,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)
val_datagen = ImageDataGenerator(rescale=1./255, validation_split=validation_split)

train_generator = train_datagen.flow_from_directory(
    base_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=seed
)

val_generator = val_datagen.flow_from_directory(
    base_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=seed
)

# ✅ Number of classes
class_indices = train_generator.class_indices
num_classes = len(class_indices)

# ✅ Build model
base_model = MobileNetV2(input_shape=(img_height, img_width, 3),
                         include_top=False,
                         weights="imagenet")
base_model.trainable = False  # Stage 1: freeze backbone

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(num_classes, activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=output)

# ✅ Stage 1: train classifier head
model.compile(optimizer=Adam(learning_rate=1e-3),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

checkpoint_path = "mobilenetv2_stage1_best.h5"
callbacks_stage1 = [
    ModelCheckpoint(checkpoint_path, monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
]

history1 = model.fit(
    train_generator,
    epochs=15,
    validation_data=val_generator,
    callbacks=callbacks_stage1
)

# ✅ Stage 2: fine-tuning
# Unfreeze last layers of base model
base_model.trainable = True
for layer in base_model.layers[:100]:   # keep early layers frozen (optional)
    layer.trainable = False

# Lower learning rate for fine-tuning
model.compile(optimizer=Adam(learning_rate=1e-5),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

checkpoint_path2 = "mobilenetv2_stage2_best.h5"
callbacks_stage2 = [
    ModelCheckpoint(checkpoint_path2, monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
]

history2 = model.fit(
    train_generator,
    epochs=20,
    validation_data=val_generator,
    callbacks=callbacks_stage2
)

# ✅ Save final model and labels
model.save("improved_mobilenetv2_plantvillage_final.h5")
with open("improved_mobilenetv2_plantvillage_class_labels.json", "w") as f:
    json.dump(class_indices, f)

print("\n✅ Training complete!")
print("Best fine-tuned model saved as mobilenetv2_stage2_best.h5")
