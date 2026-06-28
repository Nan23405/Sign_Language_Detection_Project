# import gradio as gr

# def greet(name):
#     return f"Hello {name}!"

# demo = gr.Interface(
#     fn=greet,
#     inputs="text",
#     outputs="text"
# )

# demo.launch()


import gradio as gr
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

print("Loading model...")

# Load trained model
model = load_model("models/sign_language_model.keras")

print("Model Loaded Successfully!")

# Labels
CLASS_LABELS = [
    "A","B","C","D","E","F","G","H","I","J",
    "K","L","M","N","O","P","Q","R","S","T",
    "U","V","W","X","Y","Z"
]

def predict_sign(img):

    # Resize image
    img = img.resize((128,128))

    # Convert to array
    img_array = image.img_to_array(img)

    # Normalize
    img_array = img_array / 255.0

    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array, verbose=0)

    predicted_index = np.argmax(prediction)

    confidence = float(np.max(prediction))

    return (
        CLASS_LABELS[predicted_index],
        f"{confidence*100:.2f}%"
    )

demo = gr.Interface(
    fn=predict_sign,
    inputs=gr.Image(
        type="pil",
        sources=["upload", "webcam"],
        label="Upload Image or Use Webcam"
    ),
    outputs=[
        gr.Textbox(label="Predicted Letter"),
        gr.Textbox(label="Confidence")
    ],
    title="🤟 Sign Language Detection",
    description="Upload an image or capture one using your webcam."
)

demo.launch()
