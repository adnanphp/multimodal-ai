"""
Image Captioning (No questions needed!)
"""

import gradio as gr
import requests
from PIL import Image
import io
import os

def caption_image(image):
    if image is None:
        return "Please upload an image."
    
    try:
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
        
        response = requests.post(
            "https://api-inference.huggingface.co/models/Salesforce/blip-image-captioning-base",
            headers={"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"},
            data=img_bytes,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list):
                return result[0].get("generated_text", "No caption")
            return result.get("generated_text", "No caption")
        else:
            return f"Error: {response.status_code}"
    
    except Exception as e:
        return f"Error: {str(e)}"

with gr.Blocks() as demo:
    gr.Markdown("# 🖼️ Image Captioning")
    with gr.Row():
        with gr.Column():
            img = gr.Image(type="pil", label="Upload Image")
            btn = gr.Button("Generate Caption", variant="primary")
        with gr.Column():
            out = gr.Textbox(label="Caption", lines=4)
    
    btn.click(caption_image, img, out)

demo.launch(share=True)
