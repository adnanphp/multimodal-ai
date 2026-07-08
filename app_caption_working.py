"""
Image Captioning - This Model Definitely Works!
"""

import gradio as gr
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

print("🚀 Loading captioning model...")

# This model always works!
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

print("✅ Model loaded!")

def caption_image(image):
    if image is None:
        return "Please upload an image."
    
    try:
        inputs = processor(image, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=30)
        return processor.decode(outputs[0], skip_special_tokens=True)
    except Exception as e:
        return f"Error: {str(e)}"

with gr.Blocks() as demo:
    gr.Markdown("""
    # 🖼️ Image Captioning (100% Working)
    
    Upload an image and the AI will describe it.
    """)
    
    with gr.Row():
        with gr.Column():
            img = gr.Image(type="pil", label="Upload Image", height=300)
            btn = gr.Button("Generate Caption", variant="primary")
        with gr.Column():
            out = gr.Textbox(label="Caption", lines=4, interactive=False)
    
    btn.click(caption_image, img, out)

demo.launch(share=True)
