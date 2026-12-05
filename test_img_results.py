# %% 
import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# %%
# load our best model
model = keras.models.load_model("waste_classifier.keras")

# load the class names 
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# %%
# set the image size and folder for ths images
IMG_SIZE = (128, 128)
IMAGE_FOLDER = "test_imgs"

# find all images
image_files = [
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith((".jpg"))
]

# %%
# predict each image
for filename in image_files:

    image_path = os.path.join(IMAGE_FOLDER, filename)

    # load and preprocess image
    img = Image.open(image_path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize(IMG_SIZE)

    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    # make the predictions
    preds = model.predict(img_array, verbose=0)[0]

    predicted_index = np.argmax(preds)
    predicted_class = class_names[predicted_index]
    confidence = preds[predicted_index] * 100

    # display result (prediction and confidence)
    print("\nImage:", filename)
    print("Predicted category:", predicted_class)
    print(f"Confidence: {confidence:.2f}%")

    # show all class probabilities
    for i, class_name in enumerate(class_names):
        print(f"{class_name}: {preds[i]*100:.2f}%")

    # display image and prediction
    plt.figure(figsize=(5, 4))
    plt.imshow(img)
    plt.title(
        f"Prediction: {predicted_class}\n"
        f"Confidence: {confidence:.2f}%"
    )
    plt.axis("off")
    plt.show()

# %%
