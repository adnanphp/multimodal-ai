"""
Multimodal AI Using Hugging Face Inference API
NO MODEL DOWNLOAD REQUIRED!
"""

import gradio as gr
import requests
from PIL import Image
import io
import base64
import os

# Get API key from https://huggingface.co/settings/tokens
HF_TOKEN = os.environ.get("HF_TOKEN", "YOUR_HF_TOKEN_HERE")
API_URL = "https://api-inference.huggingface.co/models/Salesforce/blip-vqa-base"

def answer_question(image, question):
    if image is None:
        return "Please upload an image first."
    if not question.strip():
        return "Please ask a question."
    
    try:
        # Convert PIL image to bytes
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
        
        # Direct API call with image bytes and question
        headers = {"Authorization": f"Bearer {HF_TOKEN}"}
        
        # The API expects image bytes directly in the request body
        response = requests.post(
            API_URL,
            headers=headers,
            data=img_bytes,
            params={"question": question}
        )
        
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0].get("answer", "No answer found")
            return result.get("answer", "No answer found")
        else:
            return f"Error: {response.status_code} - {response.text}"
    
    except Exception as e:
        return f"Error: {str(e)}"

# Gradio interface
with gr.Blocks(title="VQA Assistant") as demo:
    gr.Markdown("""
    # 🖼️ Visual Question Answering (API Version)
    
    Upload an image and ask a question. Uses Hugging Face API - no model download!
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
