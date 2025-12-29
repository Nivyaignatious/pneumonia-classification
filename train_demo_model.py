import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Set paths and settings
data_dir = "demo_dataset"
img_size = (224, 224)
batch_size = 2

# Load data (no validation split because small dataset)
datagen = ImageDataGenerator(rescale=1./255)

train_data = datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary'
)

# MobileNetV2 base model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Freeze base layers

# Add custom head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(64, activation='relu')(x)
preds = Dense(1, activation='sigmoid')(x)

# Final model
model = Model(inputs=base_model.input, outputs=preds)

# Compile model
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Train
model.fit(train_data, epochs=5)

# Save model
os.makedirs("model", exist_ok=True)
model.save("model/pneumonia_classifier.keras")
print("✅ Model saved at 'model/pneumonia_classifier.keras'")
