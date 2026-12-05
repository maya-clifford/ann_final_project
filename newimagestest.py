# %%
# Importing libraries
import random

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
import json
from datasets import concatenate_datasets, load_dataset
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# %%
# Importing the dataset from Hugging Face
ds = load_dataset("kdkd1/waste-garbage-management-dataset")
print(ds)

# %%
train = ds["train"]
old_names = train.features["label"].names
print(old_names)

# Rename labels to match our desired categories
rename_labels = {
    "clothes": "textile",
    "shoes": "textile",
    "battery": "hazardous waste",
    "biological": "food waste",
    "trash": "residual waste",
}

def update_label(label_id):
    old_label = old_names[label_id]
    new_label = rename_labels.get(old_label, old_label)
    return {"new_label": new_label}

updated_train = train.map(update_label, input_columns=["label"])
updated_train = updated_train.remove_columns("label")
updated_train = updated_train.rename_column("new_label", "label")
updated_train = updated_train.class_encode_column("label")

print(updated_train.features["label"].names)

# %%
# Select up to 2,000 textile images before making the split
class_names = updated_train.features["label"].names
textile_label = class_names.index("textile")
labels = updated_train["label"]

textile_indices = [
    i for i, label in enumerate(labels) if label == textile_label
]
other_indices = [
    i for i, label in enumerate(labels) if label != textile_label
]

rng = random.Random(42)
textile_indices = rng.sample(textile_indices, min(2000, len(textile_indices)))

textile_data = updated_train.select(textile_indices)
other_data = updated_train.select(other_indices)

updated_train_less_textile = concatenate_datasets([textile_data, other_data])
updated_train_less_textile = updated_train_less_textile.shuffle(seed=42)
print("New dataset size:", len(updated_train_less_textile))

# %%
train_test_split2 = updated_train_less_textile.train_test_split(
    test_size=0.2,
    seed=42,
    stratify_by_column="label",
)

# %%
# Resize images as they are loaded in batches
IMG_SIZE = (128, 128)
BATCH_SIZE = 4

def make_batches(split):
    def generate_images():
        for example in split:
            img = example["image"].convert("RGB").resize(IMG_SIZE)
            yield np.asarray(img, dtype=np.uint8), np.int32(example["label"])

    dataset = tf.data.Dataset.from_generator(
        generate_images,
        output_signature=(
            tf.TensorSpec(shape=(*IMG_SIZE, 3), dtype=tf.uint8),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    )
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(len(split)))
    return dataset.batch(BATCH_SIZE).prefetch(1)

train_batches2 = make_batches(train_test_split2["train"])
test_batches2 = make_batches(train_test_split2["test"])

# %%
base_model = keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    weights="imagenet",
    include_top=False,
    pooling="avg",
)
base_model.trainable = False

inputs = keras.Input(shape=(*IMG_SIZE, 3), dtype="float32")
x = preprocess_input(inputs)
x = base_model(x, training=False)
outputs = keras.layers.Dense(len(class_names), activation="softmax")(x)

model2 = keras.Model(inputs, outputs)
model2.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model2.summary()

# %%
history = model2.fit(
    train_batches2,
    validation_data=test_batches2,
    epochs=5,
)
print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")


# %% 
# save model
model2.save("waste_classifier.keras")

# convert the numbers for each class that were assigned during training back to their class names 
with open("class_names.json", "w") as f:
    json.dump(class_names, f)

# %%
