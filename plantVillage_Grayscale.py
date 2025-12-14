import os
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# 🔹 Dataset path
dataset_path = r"D:\fypdataset\plant village dataset labeleld(claude)\PlantVillage Dataset (Labeled)\Grayscale Images"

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
epochs = 5

# 🔹 Step 3: Data generators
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

# 🔹 Step 4: Load pretrained model (trained on color images)
old_model = load_model("plantvillage_mobilenetv2.h5")
print("✅ Loaded old model")

# 🔹 Step 5: Rebuild model with 25-class output
# Extract base MobileNetV2 from inside the sequential model
mobilenet_base = old_model.layers[0]  # this is MobileNetV2
mobilenet_base.trainable = False  # freeze again (optional)

# New model definition
input_tensor = Input(shape=(img_height, img_width, 3))
x = mobilenet_base(input_tensor, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.2)(x)
output = Dense(train_gen.num_classes, activation='softmax')(x)
model = Model(inputs=input_tensor, outputs=output)
print(f"🔁 Rebuilt model with new Dense({train_gen.num_classes}) layer")

# 🔹 Step 6: Compile
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 🔹 Step 7: Train
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs
)

# 🔹 Step 8: Save
model.save("plantvillage_mobilenetv2_extended.h5")
print("💾 Saved model as plantvillage_mobilenetv2_extended.h5")

# 🔹 Step 9: Plot
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()
