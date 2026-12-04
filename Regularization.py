# %%
## importing libraries
import random
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Rescaling, Input
from keras.regularizers import l1, l2
from sklearn.metrics import classification_report
from datasets import load_dataset

# %%
# batch_size is how many images the model looks at before it updates itself
epochs = 20
long_epochs = 50
batch_size = 32
IMG_SIZE = (128, 128)

# %%
# load the hugging face dataset
ds = load_dataset("kdkd1/waste-garbage-management-dataset")
print(ds)

train = ds["train"]
old_names = train.features["label"].names
print(old_names)

# %%
# rename the labels to our copenhagen recycling categories
# anything not in this list keeps its old name
rename_labels = {
    "clothes": "textile",
    "shoes": "textile",
    "battery": "hazardous waste",
    "biological": "food waste",
    "trash": "residual waste",
}

old_ids = train["label"]
new_labels = [rename_labels.get(old_names[i], old_names[i]) for i in old_ids]

updated_train = train.remove_columns("label").add_column("label", new_labels)
updated_train = updated_train.class_encode_column("label")

class_names = updated_train.features["label"].names
print(class_names)
print(len(class_names))

# %%
# eda: how many photos are in each new category
new_count = pd.Series(new_labels).value_counts()
print(new_count)

plt.bar(new_count.index, new_count.values)
plt.title('Value counts for each new label corresponding to \n Copenhagen recycling categories')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# %%
# textile is way bigger than everything else so cap it at 2000 images
textile_id = class_names.index("textile")
all_labels = updated_train["label"]

textile_idx = [i for i, l in enumerate(all_labels) if l == textile_id]
other_idx = [i for i, l in enumerate(all_labels) if l != textile_id]

random.seed(42)
textile_idx = random.sample(textile_idx, min(2000, len(textile_idx)))

capped = updated_train.select(textile_idx + other_idx).shuffle(seed=42)
print(len(capped))

# %%
# eda again to check the cap worked
capped_count = pd.Series([class_names[i] for i in capped["label"]]).value_counts()
print(capped_count)

plt.bar(capped_count.index, capped_count.values)
plt.title('Value counts after capping textile at 2000')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# %%
# split into train and test, stratified so each class keeps its share
# same seed as the group so we get the same test set
split = capped.train_test_split(test_size=0.2, seed=42, stratify_by_column='label')
print(split)

# %%
# split a validation set off the training data so can compare lambdas without touching the test set
val_split = split["train"].train_test_split(test_size=0.2, seed=42, stratify_by_column='label')
train_data = val_split["train"]
val_data = val_split["test"]
test_data = split["test"]
print(len(train_data), len(val_data), len(test_data))

# %%
# resize images as they are loaded in batches
# nothing is saved to disk and no big arrays are held in memory to fix crashing problem
# shuffle mixes the order every epoch (only for training)
def make_batches(data, shuffle=False):
    def generate_images():
        for example in data:
            img = example["image"].convert("RGB").resize(IMG_SIZE)
            yield np.asarray(img, dtype=np.uint8), np.int32(example["label"])

    dataset = tf.data.Dataset.from_generator(
        generate_images,
        output_signature=(
            tf.TensorSpec(shape=(*IMG_SIZE, 3), dtype=tf.uint8),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    )
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(len(data)))
    if shuffle:
        dataset = dataset.shuffle(500)
    return dataset.batch(batch_size).prefetch(1)

train_batches = make_batches(train_data, shuffle=True)
val_batches = make_batches(val_data)
test_batches = make_batches(test_data)# no shuffle so predictions line up with y_test

# only the label column is read here so no images get opened
y_test = np.asarray(test_data["label"])

# %%
# same cnn every time, only the regularizer changes (reg=None is control)
# the seed is reset inside so every model starts from the same random numbers
def make_cnn(reg=None):
    keras.backend.clear_session()# clears leftovers from the last model
    keras.utils.set_random_seed(42)
    model = Sequential()
    model.add(Input(shape=(128, 128, 3)))
    model.add(Rescaling(1./255))
    model.add(Conv2D(32, 3, activation='relu', kernel_regularizer=reg))
    model.add(MaxPooling2D())
    model.add(Conv2D(64, 3, activation='relu', kernel_regularizer=reg))
    model.add(MaxPooling2D())
    model.add(Flatten())
    model.add(Dense(64, activation='relu', kernel_regularizer=reg))
    model.add(Dense(len(class_names), activation='softmax'))

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# %%
# make the empty dictionaries
# reg_histories holds plain dictionaries of numbers (loss, accuracy and so on) for each model
reg_models = {}
reg_histories = {}

# %%
# model 1: control, no regularization
reg_models['control'] = make_cnn()
history = reg_models['control'].fit(train_batches, epochs=epochs, validation_data=val_batches)
reg_histories['control'] = history.history
gc.collect()

# %%
# train loss in blue and validation loss in orange
# if train loss keeps dropping but val loss goes back up, the model is overfitting
# with only 1 epoch you will just see one dot, thats normal
plt.plot(reg_histories['control']['loss'], label='loss', marker='o')
plt.plot(reg_histories['control']['val_loss'], label='val_loss', marker='o')
plt.legend();

# %%
# model 2: L2 with lambda 0.001
reg_models['L2 0.001'] = make_cnn(l2(0.001))
history = reg_models['L2 0.001'].fit(train_batches, epochs=epochs, validation_data=val_batches)
reg_histories['L2 0.001'] = history.history
gc.collect()

# %%
# model 3: L2 with lambda 0.01
reg_models['L2 0.01'] = make_cnn(l2(0.01))
history = reg_models['L2 0.01'].fit(train_batches, epochs=epochs, validation_data=val_batches)
reg_histories['L2 0.01'] = history.history
gc.collect()

# %%
# model 4: L1 with lambda 0.00001
# the l1 lambdas are much smaller than l2 because the dense layer has millions of weights
# and l1 adds up all of them, so a big lambda would crush the model
reg_models['L1 0.00001'] = make_cnn(l1(0.00001))
history = reg_models['L1 0.00001'].fit(train_batches, epochs=epochs, validation_data=val_batches)
reg_histories['L1 0.00001'] = history.history
gc.collect()

# %%
# model 5: L1 with lambda 0.0001
reg_models['L1 0.0001'] = make_cnn(l1(0.0001))
history = reg_models['L1 0.0001'].fit(train_batches, epochs=epochs, validation_data=val_batches)
reg_histories['L1 0.0001'] = history.history
gc.collect()

# %%
# train loss vs validation loss for every model
# the loss for regularized models includes the penalty so dont compare loss between models
# compare accuracy instead
n = len(reg_histories)
fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
for ax, name in zip(axes[0], reg_histories):
    ax.plot(reg_histories[name]['loss'], label='loss', marker='o')
    ax.plot(reg_histories[name]['val_loss'], label='val_loss', marker='o')
    ax.set_title(name)
    ax.legend()
plt.tight_layout()
plt.show()

# %%
# model.weights goes kernel, bias, kernel, bias, so [0::2] is just the kernels
def avg_abs_weight(model):
    kernels = model.weights[0::2]
    all_weights = np.concatenate([k.numpy().ravel() for k in kernels])
    return np.mean(np.abs(all_weights))

# final accuracies and weight size for every model
# the gap between train and val accuracy is how much it overfits
for name in reg_models:
    h = reg_histories[name]
    print(name, '| train acc', round(h['accuracy'][-1], 3),
          '| val acc', round(h['val_accuracy'][-1], 3),
          '| avg weight', round(avg_abs_weight(reg_models[name]), 4))


