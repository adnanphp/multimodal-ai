"""
Tiny VQA Model - Runs Completely Offline After Download
"""

import gradio as gr
from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import torch

print("🚀 Loading tiny VQA model...")
print("📥 This will download ~200 MB once, then work offline")

# Use the smaller base model
processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

print("✅ Model loaded successfully!")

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
with gr.Blocks(title="VQA (Offline)") as demo:
    gr.Markdown("""
    # 🖼️ Visual Question Answering (Offline)
    
    This runs completely locally - no internet needed after first download!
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
