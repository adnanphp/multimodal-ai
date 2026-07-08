"""
Multimodal AI: Visual Question Answering with BLIP (Lighter Version)
"""

import gradio as gr
from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import torch

print("🚀 Loading BLIP model (lighter version)...")

# Load lighter model
processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

print("✅ Model loaded successfully!")

def answer_question(image, question):
    """Answer a question about an image"""
    if image is None:
        return "Please upload an image first."
    
    if not question.strip():
        return "Please ask a question."
    
    try:
        # Process
        inputs = processor(image, question, return_tensors="pt")
        
        # Generate answer
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=50, min_length=5)
        
        answer = processor.decode(outputs[0], skip_special_tokens=True)
        return answer.strip()
    
    except Exception as e:
        return f"Error: {str(e)}"

# Gradio interface
with gr.Blocks(title="VQA Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🖼️ Visual Question Answering
    
    Upload an image and ask a question about it.
    """)
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(label="Upload Image", type="pil", height=300)
            question_input = gr.Textbox(label="Question", placeholder="Ask about the image...")
            submit_btn = gr.Button("Answer", variant="primary")
        with gr.Column():
            answer_output = gr.Textbox(label="Answer", lines=4, interactive=False)
    
    submit_btn.click(
        answer_question,
        inputs=[image_input, question_input],
        outputs=answer_output
    )

if __name__ == "__main__":
    demo.launch()
