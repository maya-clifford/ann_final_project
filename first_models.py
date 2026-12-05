# %% 
## Attempting to import data set and clean it up to match our desired categories 
## Importing Libraries
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from datasets import concatenate_datasets
import random
import gc
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

# %%
##Importing the dataset from Hugging Face
from datasets import load_dataset

ds = load_dataset("kdkd1/waste-garbage-management-dataset")
print(ds)

# %%
train = ds["train"]
old_names = train.features["label"].names
print(old_names)
# Renaming the labels to match our desired categories
    #Setting the new names for the labels
rename_labels = {
    "clothes": "textile",
    "shoes": "textile",
    "battery": "hazardous waste", 
    'biological': 'food waste', 
    'trash': 'residual waste'
}   
    #updating the labels in the dataset to match our desired categories
def update_label(label_id):
    old_label = old_names[label_id]
    new_label = rename_labels.get(old_label, old_label)
    return {"new_label": new_label}
    #mapping the update_label function to the train dataset to update the labels
updated_train = train.map(update_label, input_columns=["label"])
    #removing the old label column and renaming the new label column to "label"
updated_train = updated_train.remove_columns("label")
updated_train = updated_train.rename_column("new_label", "label")
    #setting the numeric class labels to match the new label names 
updated_train = updated_train.class_encode_column("label")

print(updated_train.features["label"].names)

# %% 
# do some eda on the data to visualize class distributions 
# convert the data into a data frame for visualzation
train_df = train.remove_columns("image").to_pandas()
train_df.head()

# %%
# change the label names back to the originial label since they were switched to numbers 
names = train.features["label"].names
train_df["label_name"] = train_df["label"].map(lambda i: names[i])
# get the value counts of each class in the data frame 
count = train_df["label_name"].value_counts()
print(count)

# %% 
# plot the results in a bar chart 
plt.bar(count.index, count.values)
plt.title('Value counts for each original label')
plt.xticks(rotation=45)
plt.show()

# %% 
# make a dataframe that replaces the old labels with our new ones
new_label_train_df = train_df.copy()
new_label_train_df["label_name"] = train_df["label_name"].replace(rename_labels)

# %%
# get the value counts for our new categories 
new_count = new_label_train_df["label_name"].value_counts()
print(new_count)

# %%
# plot those results in a bar chart 
plt.bar(new_count.index, new_count.values)
plt.title('Value counts for each new label corresponding to \n Copenhagen recycling categories')
plt.xticks(rotation=45)
plt.show()

# %%
#Splitting the dataset into training and testing sets
train_test_split = updated_train.train_test_split(test_size=0.2, seed=42, stratify_by_column='label')
#printing the train-test split 
print("Train-Test Split:")
print(train_test_split)
#printing training and testing sets and their label names
print("Training Set")
print(train_test_split["train"])
print("Training Set Label Names:")
print(train_test_split["train"].features["label"].names)
#printing testing set and its label names
print("Testing Set")
print(train_test_split["test"])
print("Testing Set Label Names:")
print(train_test_split["test"].features["label"].names) 

# %%
# resize images for training 

# set the desired image size 
IMG_SIZE = (128, 128)   

# preprocess the images by converting them to RGB with our specified image size
def preprocess(batch):
    batch["image"] = [img.convert("RGB").resize(IMG_SIZE) for img in batch["image"]]
    return batch

# do the preprocessing on the data 
train_test_split = train_test_split.map(preprocess, batched=True)

# %%
# convert train and test to arrays 
def to_numpy(split):
    n = len(split)
    X = np.empty((n, 128, 128, 3), dtype=np.uint8)   
    for i, img in enumerate(split["image"]):
        X[i] = np.array(img)
    y = np.array(split["label"])
    return X, y

# make our X and y splits for train and test to allow for training the model
X_train, y_train = to_numpy(train_test_split["train"])
X_test, y_test = to_numpy(train_test_split["test"])

# print the shapes of the train arrays to ensure it worked properly
print(X_train.shape)  
print(y_train.shape)  

# %%
# try a simple CNN to ensure that the reshaping made it so the images 
# can be passed through the network

model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    layers.Rescaling(1./255),                  
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.5),                      
    layers.Dense(9, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",    
    metrics=["accuracy"],
)

model.summary()
# %%
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=5,
    batch_size=8,
)

# %% 
# print the accuracy on the test set
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f'Test accuracy: {test_accuracy:.4f}')

# %% 
# print confusion matrix

# get the model's predictions on the test set
preds = model.predict(X_test)

# find the predicted class by choosing the one with the highest probability
y_pred = np.argmax(preds, axis=1)

# create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# get the actual class names 
class_names = updated_train.features["label"].names

# plot confusion matrix
plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.title("Confusion Matrix")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# print classification report
print(classification_report(
    y_test,
    y_pred,
    target_names=class_names
))

# %%
# try only training with 2000 datapoints in textile category

# get the label names and the index of all data points with textile label
label_names = updated_train.features["label"].names
textile_label = label_names.index("textile")

# get indices of textile and not textile datapoints
textile_indices = [
    i for i, label in enumerate(updated_train["label"])
    if label == textile_label
]

other_indices = [
    i for i, label in enumerate(updated_train["label"])
    if label != textile_label
]

# select 2,000 random textile datapoints from the indicies 
random.seed(42)

textile_indices = random.sample(
    textile_indices,
    min(2000, len(textile_indices))
)

# create subsets of textile and other data
textile_data = updated_train.select(textile_indices)
other_data = updated_train.select(other_indices)

# combine datasets to get our new dataset
updated_train_less_textile = concatenate_datasets([
    textile_data,
    other_data
])

# shuffle the data so the textile indicies aren't all together 
updated_train_less_textile = updated_train_less_textile.shuffle(seed=42)

# print the new dataset size to check that it worked properly
print("New dataset size:", len(updated_train_less_textile))

# %%
# split into train and test
train_test_split2 = updated_train_less_textile.train_test_split(test_size=0.2, seed=42, stratify_by_column='label')

# %% 
# resize images
IMG_SIZE = (128, 128)   

train_test_split2 = train_test_split2.map(preprocess, batched=True)
# %% 
# convert to numpy arrays
X_train2, y_train2 = to_numpy(train_test_split2["train"])
X_test2, y_test2 = to_numpy(train_test_split2["test"])


# %% 
# delete variables from the first training experiment to prevent the kernel from crashing
del X_train, X_test, y_train, y_test

# clear TensorFlow's previous model
tf.keras.backend.clear_session()

# run garbage collection
gc.collect()
# %%
# make a second, more complex model with the new smaller dataset
model2 = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    layers.Rescaling(1./255),                  
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.5),                      
    layers.Dense(9, activation="softmax"),
])

model2.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",    
    metrics=["accuracy"],
)

model2.summary()
# %%
history = model2.fit(
    X_train2, y_train2,
    validation_data=(X_test2, y_test2),
    epochs=5,
    batch_size=8,
)

# %% 
test_loss2, test_accuracy2 = model2.evaluate(X_test2, y_test2)
print(f'Test accuracy: {test_accuracy2:.4f}')
# %% 
# print confusion matrix
preds2 = model2.predict(X_test2)
y_pred2 = np.argmax(preds2, axis=1)
cm2 = confusion_matrix(y_test2, y_pred2)
class_names = updated_train_less_textile.features["label"].names
plt.figure(figsize=(10, 8))

sns.heatmap(
    cm2,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.title("Confusion Matrix")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

print(classification_report(
    y_test2,
    y_pred2,
    target_names=class_names
))


# %%
# try another even more complex model
model3 = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    layers.Rescaling(1./255),                  
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.5),                      
    layers.Dense(9, activation="softmax"),
])

model3.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",    
    metrics=["accuracy"],
)

model3.summary()

# %% 
history = model3.fit(
    X_train2, y_train2,
    validation_data=(X_test2, y_test2),
    epochs=7,
    batch_size=8,
)

# %% 
test_loss3, test_accuracy3 = model3.evaluate(X_test2, y_test2)
print(f'Test accuracy: {test_accuracy3:.4f}')
# %% 
# print confusion matrix 
preds3 = model3.predict(X_test2)
y_pred3 = np.argmax(preds3, axis=1)
cm3 = confusion_matrix(y_test2, y_pred3)
class_names = updated_train_less_textile.features["label"].names

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm3,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.title("Confusion Matrix")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# Print classification report
print(classification_report(
    y_test2,
    y_pred3,
    target_names=class_names
))


# %% 
# try the previous model with balanced class weights so it pays more attention 
# to the classes with less data points during training
classes = np.unique(y_train2)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train2
)

class_weights = dict(zip(classes, weights))

history = model3.fit(
    X_train2, y_train2,
    validation_data=(X_test2, y_test2),
    epochs=7,
    batch_size=8,
    class_weight=class_weights
)

# %% 
test_loss3, test_accuracy3 = model3.evaluate(X_test2, y_test2)
print(f'Test accuracy: {test_accuracy3:.4f}')
# %% 
# print confusion matrix
preds3 = model3.predict(X_test2)
y_pred3 = np.argmax(preds3, axis=1)
cm3 = confusion_matrix(y_test2, y_pred3)
class_names = updated_train_less_textile.features["label"].names

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm3,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.title("Confusion Matrix")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

print(classification_report(
    y_test2,
    y_pred3,
    target_names=class_names
))
