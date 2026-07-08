"""
Multimodal AI: Visual Question Answering with BLIP (Base)
Model size: ~500 MB - Fits on any system!
"""

import gradio as gr
from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import torch

print("🚀 Loading BLIP Base model (~500 MB)...")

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

with gr.Blocks(title="Visual Question Answering", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🖼️ Visual Question Answering (BLIP Base)
    
    Upload an image and ask a question about it. This model is lightweight (~500 MB)!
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
