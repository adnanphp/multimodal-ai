"""
Visual Question Answering with ViLT (No complex API)
"""

import gradio as gr
import requests
from PIL import Image
import io
import os
import base64

HF_TOKEN = os.environ.get("HF_TOKEN", "YOUR_TOKEN_HERE")
MODEL = "dandelin/vilt-b32-finetuned-vqa"

def answer_question(image, question):
    if image is None:
        return "Please upload an image first."
    if not question.strip():
        return "Please ask a question."
    
    try:
        # Convert image to bytes
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
        
        # Use the correct API format
        headers = {
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        }
        
        # Send image as base64
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        payload = {
            "inputs": {
                "image": img_base64,
                "question": question
            }
        }
        
        response = requests.post(
            f"https://api-inference.huggingface.co/models/{MODEL}",
            headers=headers,
            json=payload,
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0].get("answer", "No answer found")
            return result.get("answer", "No answer found")
        else:
            return f"Error: {response.status_code} - {response.text[:200]}"
    
    except Exception as e:
        return f"Error: {str(e)}"

# Gradio interface
with gr.Blocks(title="VQA with ViLT") as demo:
    gr.Markdown("""
    # 🖼️ Visual Question Answering
    
    Upload an image and ask a question about it.
    Uses the ViLT model (faster and more reliable).
    """)
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(label="Upload Image", type="pil", height=300)
            question_input = gr.Textbox(label="Question", placeholder="What's in this image?")
            submit_btn = gr.Button("Answer", variant="primary")
        with gr.Column():
            answer_output = gr.Textbox(label="Answer", lines=4, interactive=False)
    
    submit_btn.click(
        answer_question,
        inputs=[image_input, question_input],
        outputs=answer_output
    )

if __name__ == "__main__":
    demo.launch(share=True)
