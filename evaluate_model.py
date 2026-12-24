import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import image_dataset_from_directory, custom_object_scope
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Define paths
VAL_DIR = r"New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\valid"
MODEL_PATH = "best_model_mobilenetv2.h5"

print("Loading validation dataset...")
# 2. Load the validation dataset
val_dataset = image_dataset_from_directory(
    VAL_DIR,
    image_size=(224, 224),  # Standard input size for MobileNetV2
    batch_size=32,
    shuffle=False           # Crucial: Keep order consistent for evaluation metrics
)

# Extract class names
class_names = val_dataset.class_names
print(f"Found {len(class_names)} classes: {class_names}")

# Optimize performance using prefetching
AUTOTUNE = tf.data.AUTOTUNE
val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)

print("Validation dataset loaded successfully!")

# 3. Robust Custom Object to handle the serialization argument safely
class TrueDivide(tf.keras.layers.Layer):
    def __init__(self, divisor=127.5, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.divisor = divisor

    def call(self, inputs):
        return tf.math.divide(inputs, self.divisor)

    def get_config(self):
        config = super().get_config()
        config.update({"divisor": self.divisor})
        return config

# 4. Load the trained model using custom_object_scope
print(f"Loading trained model from {MODEL_PATH}...")
if os.path.exists(MODEL_PATH):
    with custom_object_scope({'TrueDivide': TrueDivide}):
        model = load_model(MODEL_PATH)
    print("Model loaded successfully!")
else:
    raise FileNotFoundError(f"Could not find model file at: {MODEL_PATH}")

# 5. Predict and collect true labels
print("Running predictions on the validation set...")
y_true = []
y_pred = []

for images, labels in val_dataset:
    predictions = model.predict(images, verbose=0)
    y_pred.extend(np.argmax(predictions, axis=1))
    y_true.extend(labels.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# 6. Calculate Metrics
print("\n" + "="*50)
print("COMPUTING EVALUATION METRICS")
print("="*50)

# Classification report gives Precision, Recall, and F1-Score per class
report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
print(classification_report(y_true, y_pred, target_names=class_names))

overall_accuracy = report['accuracy']
print(f"Overall Accuracy: {overall_accuracy * 100:.2f}%\n")

# 7. Generate and Plot Confusion Matrix
print("Generating Confusion Matrix...")
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix - Plant Disease Classification')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

# Save the confusion matrix figure locally
output_cm_path = "confusion_matrix.png"
plt.savefig(output_cm_path)
print(f"Confusion matrix plot saved successfully as '{output_cm_path}'!")
plt.show()