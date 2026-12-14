import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models


# =====================================
# 1. PROJECT SETTINGS
# =====================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "ginger_dataset"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 4
EPOCHS = 10
SEED = 123

CATEGORIES = [
    "Healthy",
    "Bacterial_Wilt",
    "Leaf_Blight"
]


# =====================================
# 2. CHECK DATASET FOLDERS
# =====================================

print("\nChecking ginger dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

for category in CATEGORIES:
    folder = DATASET_PATH / category

    if not folder.exists():
        raise FileNotFoundError(
            f"Missing category folder: {folder}"
        )

    images = [
        file for file in folder.iterdir()
        if file.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    print(f"{category}: {len(images)} images")

    if len(images) < 2:
        raise ValueError(
            f"Add at least 2 images to {category}"
        )


# =====================================
# 3. LOAD TRAINING DATA
# =====================================

print("\nLoading training images...")

train_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CATEGORIES
)


# =====================================
# 4. LOAD VALIDATION DATA
# =====================================

print("\nLoading validation images...")

val_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CATEGORIES
)


print("\nClass names:", train_data.class_names)

# Save class names for Flask prediction
with open(BASE_DIR / "ginger_classes.json", "w") as file:
    json.dump(train_data.class_names, file)


# =====================================
# 5. IMPROVE DATA LOADING
# =====================================

AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(
    buffer_size=AUTOTUNE
)

val_data = val_data.prefetch(
    buffer_size=AUTOTUNE
)


# =====================================
# 6. DATA AUGMENTATION
# =====================================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])


# =====================================
# 7. BUILD CNN MODEL
# =====================================

print("\nBuilding ginger disease detection model...")

model = models.Sequential([

    layers.Input(shape=(224, 224, 3)),

    data_augmentation,

    layers.Rescaling(1.0 / 255),

    layers.Conv2D(
        32, (3, 3),
        activation="relu"
    ),
    layers.MaxPooling2D(),

    layers.Conv2D(
        64, (3, 3),
        activation="relu"
    ),
    layers.MaxPooling2D(),

    layers.Conv2D(
        128, (3, 3),
        activation="relu"
    ),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),

    layers.Dropout(0.5),

    layers.Dense(
        len(CATEGORIES),
        activation="softmax"
    )
])


# =====================================
# 8. COMPILE MODEL
# =====================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# =====================================
# 9. TRAIN MODEL
# =====================================

print("\nStarting ginger disease model training...")

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
]

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)


# =====================================
# 10. EVALUATE MODEL
# =====================================

print("\nEvaluating model...")

loss, accuracy = model.evaluate(val_data)

print(f"\nValidation Loss: {loss:.4f}")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")


# =====================================
# 11. SAVE TRAINED MODEL
# =====================================

MODEL_PATH = BASE_DIR / "ginger_disease_model.keras"

model.save(MODEL_PATH)

print("\nTraining completed!")
print("Model saved as ginger_disease_model.keras")
print("Class names saved as ginger_classes.json")