"""
Alternative endpoint for VQA
"""

import gradio as gr
import requests
from PIL import Image
import io
import os

def answer_question(image, question):
    if image is None:
        return "Please upload an image."
    if not question.strip():
        return "Please ask a question."
    
    try:
        # Convert image to bytes
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
        
        # Use the API with a different base URL
        headers = {"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"}
        
        # Try with the image in the data field
        response = requests.post(
            "https://api-inference.huggingface.co/models/Salesforce/blip-vqa-base",
            headers=headers,
            data=img_bytes,
            params={"question": question},
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list):
                return result[0].get("answer", "No answer")
            return result.get("answer", "No answer")
        else:
            return f"Error: {response.status_code} - {response.text[:100]}"
    
    except requests.exceptions.Timeout:
        return "Request timed out. Please try again."
    except Exception as e:
        return f"Error: {str(e)}"

with gr.Blocks() as demo:
    gr.Markdown("# 🖼️ VQA with BLIP")
    
    with gr.Row():
        with gr.Column():
            img = gr.Image(type="pil", label="Upload Image")
            q = gr.Textbox(label="Question", placeholder="What's in this image?")
            btn = gr.Button("Ask", variant="primary")
        with gr.Column():
            out = gr.Textbox(label="Answer", lines=4)
    
    btn.click(answer_question, [img, q], out)

demo.launch(share=True)
