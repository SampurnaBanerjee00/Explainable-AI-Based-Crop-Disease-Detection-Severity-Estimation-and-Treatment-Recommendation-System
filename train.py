import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2 # You can change to ResNet50 or EfficientNetB0
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# 1. Configuration Constants
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
DATA_DIR = "New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)"

train_dir = f"{DATA_DIR}/train"
valid_dir = f"{DATA_DIR}/valid"

print("Loading Training Dataset...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=True
)

print("Loading Validation Dataset...")
val_ds = tf.keras.utils.image_dataset_from_directory(
    valid_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"\nTotal Disease Classes: {num_classes}")

# Optimize dataset performance with prefetching
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# 2. Build Transfer Learning Model (MobileNetV2)
print("\nBuilding MobileNetV2 Architecture...")
base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False  # Freeze base layers initially

inputs = tf.keras.Input(shape=(224, 224, 3))
# Rescale pixel values if required, or let MobileNetV2 handle preprocessing
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x, training=False)

# Custom Classification Head matching your presentation specifications
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = models.Model(inputs, outputs)

# 3. Compile Model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 4. Callbacks for checkpointing and early stopping
callbacks = [
    ModelCheckpoint("best_model_mobilenetv2.h5", save_best_only=True, monitor='val_accuracy', mode='max'),
    EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)
]

# 5. Start Training
print("\nStarting Model Training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

print("\nTraining completed! Best model saved as 'best_model_mobilenetv2.h5'.")
