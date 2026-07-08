"""
VQA Model - Load from Cache (No Download!)
"""

import gradio as gr
from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import torch
import os

# Force offline mode to use cached models
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

print("🚀 Loading BLIP-VQA-Base from cache...")

# Load from local cache
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-vqa-base",
    local_files_only=True
)
model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base",
    local_files_only=True
)

print("✅ Model loaded successfully from cache!")

def answer_question(image, question):
    if image is None:
        return "Please upload an image first."
    if not question.strip():
        return "Please ask a question."
    
    try:
        inputs = processor(image, question, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=50, min_length=5)
        answer = processor.decode(outputs[0], skip_special_tokens=True)
        return answer.strip()
    except Exception as e:
        return f"Error: {str(e)}"

# Gradio interface
with gr.Blocks(title="VQA Assistant") as demo:
    gr.Markdown("""
    # 🖼️ Visual Question Answering
    
    Upload an image and ask a question about it.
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
