import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
# Load the pre-trained model
# Raw string (r) use karein taake backslashes (\) error na dein
@st.cache_resource
def get_model():
    model_path = r'D:\OneDrive - Religiousif\Python\Assignments\Streamlit web interface for the Handwritten Digit Recognition model 4th Project\digit_recognizer_ai_model.h5'
    # Model load karein
    return load_model(model_path)
model = get_model()

st.title("Handwritten Digit Recognizer")
st.write("Upload an image of any handwritten digit from 0 to 9 and the model will predict the digit.")
uploaded_file = st.file_uploader("Chose an image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    # Display the uploaded image
    Image.open(uploaded_file).save("uploaded_image.png")
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
    # Preprocess the image
    image = Image.open(uploaded_file).convert('L')  # Convert to grayscale
    image = image.resize((28, 28))  # Resize to 28x28
    image_array = np.array(image)
    image_array = image_array / 255.0 # Normalize the image
    image_array = image_array.reshape(1,784)  # Reshape for the model
    # Make prediction
    prediction = model.predict(image_array)
    predicted_digit = np.argmax(prediction)
    st.write(f"The predicted digit is: **{predicted_digit}**")

