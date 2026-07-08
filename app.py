"""
Multimodal AI: Visual Question Answering with BLIP-2
"""

import gradio as gr
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
import torch

print("🚀 Loading BLIP-2 model...")
print("📸 This may take a few minutes to download the model.")

# Load model and processor
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    torch_dtype=torch.float16,
    device_map="auto"
)

print("✅ Model loaded successfully!")

def answer_question(image, question):
    """
    Answer a question about an image using BLIP-2
    """
    if image is None:
        return "Please upload an image first."
    
    if not question.strip():
        return "Please ask a question about the image."
    
    try:
        # Process image and question
        inputs = processor(image, question, return_tensors="pt")
        
        # Generate answer
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=50,
                min_length=5,
                do_sample=False
            )
        
        # Decode answer
        answer = processor.decode(outputs[0], skip_special_tokens=True)
        return answer.strip()
    
    except Exception as e:
        return f"Error: {str(e)}"

# Create Gradio interface
with gr.Blocks(title="Visual Question Answering", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🖼️ Visual Question Answering with BLIP-2
    
    Upload an image and ask a question about it. The AI will analyze the image and answer your question!
    
    **Examples:**
    - "What is in this image?"
    - "How many people are there?"
    - "What color is the car?"
    - "Is this a cat or a dog?"
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            # Image upload
            image_input = gr.Image(
                label="Upload Image",
                type="pil",
                height=400
            )
            
            # Question input
            question_input = gr.Textbox(
                label="Ask a question",
                placeholder="What do you want to know about this image?",
                lines=2
            )
            
            # Submit button
            submit_btn = gr.Button("🤖 Answer Question", variant="primary")
        
        with gr.Column(scale=1):
            # Output
            answer_output = gr.Textbox(
                label="Answer",
                lines=4,
                placeholder="The AI's answer will appear here...",
                interactive=False
            )
    
    # Examples
    gr.Markdown("### 📝 Example Questions")
    with gr.Row():
        gr.Examples(
            examples=[
                ["What is in this image?"],
                ["How many objects are there?"],
                ["What colors are present?"],
                ["Is this a natural scene or urban?"],
                ["What is the main subject?"]
            ],
            inputs=question_input,
            label="Click to try these questions"
        )
    
    # Connect the button
    submit_btn.click(
        answer_question,
        inputs=[image_input, question_input],
        outputs=answer_output
    )
    
    # Also allow pressing Enter in the textbox
    question_input.submit(
        answer_question,
        inputs=[image_input, question_input],
        outputs=answer_output
    )

if __name__ == "__main__":
    demo.launch(share=True)
