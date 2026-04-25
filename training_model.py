import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# 1. Setup Data Parameters
batch_size = 32
img_height = 224
img_width = 224
data_dir = 'dataset/' # The folder containing your 5 flower sub-folders

# 2. Load the Dataset
# This automatically splits your data into 80% for training and 20% for testing
train_ds = tf.keras.utils.image_dataset_from_directory(
  data_dir,
  validation_split=0.2,
  subset="training",
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
  data_dir,
  validation_split=0.2,
  subset="validation",
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size
)

# Get the names of the flowers from the folder names
class_names = train_ds.class_names
print("Classes found:", class_names)
num_classes = len(class_names)

# Optimize data loading for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 3. Build the Model using Transfer Learning
# Load the base MobileNetV2 model, excluding its final prediction layer
base_model = MobileNetV2(input_shape=(img_height, img_width, 3),
                         include_top=False,
                         weights='imagenet')

# Freeze the base model so we don't destroy its pre-trained knowledge
base_model.trainable = False

# Add our own custom layers on top for the flowers
inputs = tf.keras.Input(shape=(img_height, img_width, 3))
# MobileNetV2 expects pixel values [-1, 1], so we rescale the [0, 255] input automatically inside the model
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
# Final layer uses softmax to output probabilities for each flower class
outputs = Dense(num_classes, activation='softmax')(x)

model = Model(inputs, outputs)

# 4. Compile the Model
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=['accuracy'])

# 5. Train the Model
epochs = 10 # You can increase this if you want it to learn longer
history = model.fit(
  train_ds,
  validation_data=val_ds,
  epochs=epochs
)

# 6. Save the Model! (Updated to the new .keras format)
model.save('flower_model.keras')
print(f"Model saved successfully! You can now use flower_model.keras in your Flask app.")