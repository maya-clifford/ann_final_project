# %%
# Importing libraries
import random

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from datasets import concatenate_datasets, load_dataset
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2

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
# Visualize the original class distribution
train_df = train.remove_columns("image").to_pandas()
train_df["label_name"] = train_df["label"].map(lambda i: old_names[i])
count = train_df["label_name"].value_counts()
print(count)

plt.figure()
plt.bar(count.index, count.values)
plt.title("Value counts for each original label")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# %%
# Visualize the renamed class distribution
new_label_train_df = train_df.copy()
new_label_train_df["label_name"] = train_df["label_name"].replace(rename_labels)
new_count = new_label_train_df["label_name"].value_counts()
print(new_count)

plt.figure()
plt.bar(new_count.index, new_count.values)
plt.title("Value counts for each new label corresponding to\nCopenhagen recycling categories")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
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
# Visualize the class distribution after removing excess textile images
remaining_labels = np.asarray(updated_train_less_textile["label"], dtype=np.int64)
remaining_counts = np.bincount(remaining_labels, minlength=len(class_names))

plt.figure(figsize=(10, 5))
bars = plt.bar(
    class_names,
    remaining_counts,
    color=["tab:orange" if name == "textile" else "tab:blue" for name in class_names],
)
plt.bar_label(bars, padding=3)
plt.margins(y=0.15)
plt.title("Class counts after capping textile at 2,000 images")
plt.ylabel("Number of images")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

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
# Adding L2 regularization to prevent overfitting
outputs = keras.layers.Dense(
    len(class_names),
    activation="softmax",
    kernel_regularizer=l2(0.001)
)(x)

model2 = keras.Model(inputs, outputs)
model2.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model2.summary()

# %%
# Implementing early stopping
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    min_delta=0.001,
    restore_best_weights=True,
    verbose=1
)

# Increasing the number of epochs and implementing early stopping
history = model2.fit(
    train_batches2,
    validation_data=test_batches2,
    epochs=50,
    callbacks=[early_stopping]
)

# Evaluating the model with the restored best weights
val_loss, val_accuracy = model2.evaluate(test_batches2)

print(f"Best epoch: {early_stopping.best_epoch + 1}")
print(f"Final validation accuracy: {val_accuracy:.4f}")
# %%
# Predictions follow the same row order as the held-out labels
preds4 = model2.predict(test_batches2)
y_pred4 = np.argmax(preds4, axis=1)
y_test2 = np.asarray(train_test_split2["test"]["label"])
class_ids = np.arange(len(class_names))

cm4 = confusion_matrix(y_test2, y_pred4, labels=class_ids)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm4,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
)
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.title("Validation Confusion Matrix")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

print(classification_report(
    y_test2,
    y_pred4,
    labels=class_ids,
    target_names=class_names,
    zero_division=0,
))
# %%
