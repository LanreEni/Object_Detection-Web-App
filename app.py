import gradio as gr
from ultralytics import YOLO
import cv2
import os

# Load your trained model
egg_model = YOLO("runs/detect/train/weights/best.pt")
coco_model = YOLO("yolov8n.pt")  # Use your custom-trained egg detection model


# Function to handle image input with model selection
def detect_objects(image, model_choice):
    if model_choice == "Egg Model":
        results = egg_model(image)[0]
    else:
        results = coco_model(image)[0]
    annotated_frame = results.plot()
    return annotated_frame

# Gradio interface with model selection
custom_css = '''
body { background: linear-gradient(135deg, #0f5132 0%, #6f42c1 80%, #000 100%) !important; }
.gradio-container { background: transparent !important; }
.gradio-container .block { background: rgba(34,34,59,0.95) !important; border-radius: 1.5rem; box-shadow: 0 8px 32px 0 rgba(31,38,135,0.37); }
.gradio-container h1, .gradio-container h2, .gradio-container h3, .gradio-container label { color: #b5ffb7 !important; }
.gradio-container .input-image, .gradio-container .output-image { border-radius: 1rem; border: 2px solid #6f42c1; box-shadow: 0 2px 8px rgba(31,38,135,0.15); }
.gradio-container .radio { background: #22223b !important; color: #fff !important; border-radius: 0.7rem; }
.gradio-container .button { background: linear-gradient(90deg, #198754 0%, #6f42c1 100%) !important; color: #fff !important; font-weight: 700; border-radius: 0.7rem; font-size: 1.1rem; }
'''

interface = gr.Interface(
    fn=detect_objects,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Radio(["Egg Model", "COCO Model"], value="Egg Model", label="Select Model")
    ],
    outputs=gr.Image(type="numpy", label="Detected Output"),
    title="Object Detector (YOLOv8)",
    description="Upload an image and select a model to detect eggs or COCO objects using YOLOv8.",
    css=custom_css
)

# Launch locally
if __name__ == "__main__":
    interface.launch()
