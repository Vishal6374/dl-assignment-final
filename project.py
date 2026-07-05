# import tensorflow as tf
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.models import Sequential, load_model
# from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
# from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
# import numpy as np
# import os, shutil, random, cv2

# # =========================
# # CONFIG
# # =========================

# SOURCE_DIR = "PlantVillage"
# TRAIN_DIR = "dataset/train"
# VAL_DIR = "dataset/validation"
# MODEL_PATH = "plant_disease_model.h5"

# IMG_SIZE = (128,128)
# BATCH_SIZE = 32
# EPOCHS = 10
# SPLIT_RATIO = 0.8

# # =========================
# # GPU OPTIMIZATION 
# # =========================

# print("Checking GPU...")
# gpus = tf.config.list_physical_devices('GPU')
# if gpus:
#     try:
#         for gpu in gpus:
#             tf.config.experimental.set_memory_growth(gpu, True)
#         tf.keras.mixed_precision.set_global_policy('mixed_float16')
#         print("✅ GPU Enabled with Mixed Precision")
#     except:
#         print("⚠️ GPU setup issue")
# else:
#     print("⚠️ No GPU detected, using CPU")

# # =========================
# # DATASET SPLIT (ONLY IF NOT EXISTS)
# # =========================

# if not os.path.exists(TRAIN_DIR) or not os.path.exists(VAL_DIR):
#     print("Splitting dataset...")

#     os.makedirs(TRAIN_DIR, exist_ok=True)
#     os.makedirs(VAL_DIR, exist_ok=True)

#     for class_name in os.listdir(SOURCE_DIR):

#         class_path = os.path.join(SOURCE_DIR, class_name)

#         if not os.path.isdir(class_path):
#             continue

#         images = [f for f in os.listdir(class_path)
#                   if f.lower().endswith((".jpg",".jpeg",".png"))]

#         random.shuffle(images)
#         split_index = int(len(images) * SPLIT_RATIO)

#         train_images = images[:split_index]
#         val_images = images[split_index:]

#         os.makedirs(os.path.join(TRAIN_DIR, class_name), exist_ok=True)
#         os.makedirs(os.path.join(VAL_DIR, class_name), exist_ok=True)

#         for img in train_images:
#             shutil.copy(os.path.join(class_path, img),
#                         os.path.join(TRAIN_DIR, class_name, img))

#         for img in val_images:
#             shutil.copy(os.path.join(class_path, img),
#                         os.path.join(VAL_DIR, class_name, img))

#     print("✅ Dataset split completed")

# else:
#     print("✅ Dataset already split. Skipping...")

# # =========================
# # DATA GENERATORS (FAST PIPELINE)
# # =========================

# train_datagen = ImageDataGenerator(
#     rescale=1./255,
#     horizontal_flip=True
# )

# val_datagen = ImageDataGenerator(rescale=1./255)

# train_data = train_datagen.flow_from_directory(
#     TRAIN_DIR,
#     target_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     class_mode='categorical'
# )

# val_data = val_datagen.flow_from_directory(
#     VAL_DIR,
#     target_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     class_mode='categorical'
# )

# class_names = list(train_data.class_indices.keys())

# # =========================
# # MODEL (ONLY IF NOT EXISTS)
# # =========================

# if not os.path.exists(MODEL_PATH):

#     print("Training model...")

#     model = Sequential([
#         Conv2D(32,(3,3),activation='relu',input_shape=(128,128,3)),
#         MaxPooling2D(2,2),

#         Conv2D(64,(3,3),activation='relu'),
#         MaxPooling2D(2,2),

#         Conv2D(128,(3,3),activation='relu'),
#         MaxPooling2D(2,2),

#         Flatten(),
#         Dense(128,activation='relu'),
#         Dropout(0.5),
#         Dense(train_data.num_classes,activation='softmax', dtype='float32')
#     ])

#     model.compile(
#         optimizer='adam',
#         loss='categorical_crossentropy',
#         metrics=['accuracy']
#     )

#     callbacks = [
#         EarlyStopping(patience=2, restore_best_weights=True),
#         ModelCheckpoint(MODEL_PATH, save_best_only=True)
#     ]

#     model.fit(
#         train_data,
#         validation_data=val_data,
#         epochs=EPOCHS,
#         callbacks=callbacks
#     )

#     print("✅ Model trained and saved")

# else:
#     print("✅ Model already exists. Loading...")
#     model = load_model(MODEL_PATH)

# # =========================
# # REAL-TIME DETECTION
# # =========================

# print("Starting real-time detection... Press 'q' to exit")

# cap = cv2.VideoCapture(0)

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # 🔥 NEW: Center Crop (IMPORTANT FIX)
#     h, w, _ = frame.shape
#     cx, cy = w//2, h//2
#     size = 200

#     crop = frame[cy-size:cy+size, cx-size:cx+size]

#     # 🔥 NEW: Draw ROI box
#     cv2.rectangle(frame,
#                   (cx-size, cy-size),
#                   (cx+size, cy+size),
#                   (0,255,0), 2)

#     img = cv2.resize(crop, IMG_SIZE)

#     # 🔥 NEW: Convert to RGB (important)
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#     img = img / 255.0
#     img = np.reshape(img, (1,128,128,3))

#     prediction = model.predict(img, verbose=0)
#     index = np.argmax(prediction)
    
#     confidence = np.max(prediction)
#     if confidence < 0.8:
#         label = "Detecting..."
#     else:
#         label = class_names[index]

#     text = f"{label} ({confidence:.2f})"

#     cv2.putText(frame, text, (20, 40),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1,
#                 (0,255,0), 2)

#     cv2.imshow("Crop Disease Detection", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

import numpy as np
import os, shutil, random, cv2

# =========================
# CONFIG
# =========================

SOURCE_DIR = "PlantVillage"
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/validation"
MODEL_PATH = "plant_disease_model.h5"

IMG_SIZE = (128,128)
BATCH_SIZE = 32
EPOCHS = 100
SPLIT_RATIO = 0.8

# =========================
# GPU CHECK
# =========================

print("Checking GPU...")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("✅ GPU detected")
else:
    print("⚠️ Using CPU")

# =========================
# DATASET SPLIT (ONLY IF NOT EXISTS)
# =========================

if not os.path.exists(TRAIN_DIR) or not os.path.exists(VAL_DIR):
    print("Splitting dataset...")

    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)

    for class_name in os.listdir(SOURCE_DIR):

        class_path = os.path.join(SOURCE_DIR, class_name)

        if not os.path.isdir(class_path):
            continue

        images = [f for f in os.listdir(class_path)
                  if f.lower().endswith((".jpg",".jpeg",".png"))]

        random.shuffle(images)
        split_index = int(len(images) * SPLIT_RATIO)

        train_images = images[:split_index]
        val_images = images[split_index:]

        os.makedirs(os.path.join(TRAIN_DIR, class_name), exist_ok=True)
        os.makedirs(os.path.join(VAL_DIR, class_name), exist_ok=True)

        for img in train_images:
            shutil.copy(os.path.join(class_path, img),
                        os.path.join(TRAIN_DIR, class_name, img))

        for img in val_images:
            shutil.copy(os.path.join(class_path, img),
                        os.path.join(VAL_DIR, class_name, img))

    print("✅ Dataset split completed")

else:
    print("✅ Dataset already split. Skipping...")

# =========================
# DATA GENERATORS
# =========================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    zoom_range=0.3,
    shear_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.5,1.5]
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_data = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

class_names = list(train_data.class_indices.keys())

# =========================
# MODEL (MobileNetV2)
# =========================

if not os.path.exists(MODEL_PATH):

    print("Training MobileNetV2 model...")

    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(128,128,3)
    )

    for layer in base_model.layers:
        layer.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(train_data.num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=outputs)

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, save_best_only=True)
    ]

    model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    print("✅ Model trained and saved")

else:
    print("✅ Model already exists. Loading...")
    model = load_model(MODEL_PATH)

# =========================
# REAL-TIME DETECTION
# =========================

print("Starting real-time detection... Press 'q' to exit")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Center Crop
    h, w, _ = frame.shape
    cx, cy = w//2, h//2
    size = 200

    crop = frame[cy-size:cy+size, cx-size:cx+size]

    # Draw box
    cv2.rectangle(frame,
                  (cx-size, cy-size),
                  (cx+size, cy+size),
                  (0,255,0), 2)

    img = cv2.resize(crop, IMG_SIZE)

    # Convert to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Preprocess for MobileNet
    img = preprocess_input(img)
    img = np.reshape(img, (1,128,128,3))

    prediction = model.predict(img, verbose=0)
    index = np.argmax(prediction)
    confidence = np.max(prediction)

    if confidence < 0.7:
        label = "Unknown / Not a leaf"
    else:
        label = class_names[index]

    text = f"{label} ({confidence:.2f})"

    cv2.putText(frame, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0), 2)

    cv2.imshow("Crop Disease Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()