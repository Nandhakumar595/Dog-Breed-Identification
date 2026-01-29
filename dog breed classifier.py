import cv2
import numpy as np
import keras
from keras.applications import ResNet50V2
from keras.applications.resnet_v2 import preprocess_input, decode_predictions
from keras.utils import load_img, img_to_array


# Load the pre-trained ResNet50V2 model
model = ResNet50V2(weights="imagenet")


def predict_dog_breed(img_path):
    """
    Predict the top-3 ImageNet classes (e.g., dog breeds) for a given image.

    Args:
        img_path (str): Path to the image file.
    """
    # Load and resize the image to 224x224 pixels
    img = load_img(img_path, target_size=(224, 224))
    x = img_to_array(img)  # Convert to NumPy array
    x = np.expand_dims(x, axis=0)  # Add batch dimension
    x = preprocess_input(x)  # Preprocess for ResNet requirements

    # Predict and decode the top-3 results
    preds = model.predict(x)
    decoded_preds = decode_predictions(preds, top=3)[0]

    # Display predictions
    print("Top predictions:")
    for i, pred in enumerate(decoded_preds, start=1):
        label = pred[1]
        confidence = pred[2] * 100
        print(f"{i}. {label}: {confidence:.2f}%")


if __name__ == "__main__":
    image_path = input("Enter the path to your dog image: ")
    predict_dog_breed(image_path)

