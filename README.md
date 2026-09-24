# 🖼️ Multimodal AI — Visual Question Answering

[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Space-yellow)](https://huggingface.co/spaces/adnanphp/multimodal-ai)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue)](https://github.com/adnanphp/multimodal-ai)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org)
[![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-green)](https://www.gradio.app)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-orange)](https://huggingface.co/docs/transformers)

> **A multimodal AI application that combines computer vision and natural language processing to answer questions about images.**

---

## 📋 Overview

This project implements a **Visual Question Answering (VQA)** application using the **BLIP-VQA-Base** vision-language model.

Users can upload an image and ask a natural-language question. The model processes both the **visual content** and the **question** to generate an answer.

```text
Image + Question
       │
       ▼
┌──────────────────────┐
│   BLIP-VQA-Base      │
│ Vision-Language      │
│       Model          │
└──────────┬───────────┘
           │
           ▼
       Answer
```

The application is deployed as an interactive **Gradio web application on Hugging Face Spaces**.

---

## 🎯 Features

* 📸 **Image Upload** — Upload images through a web interface
* ❓ **Visual Question Answering** — Ask natural-language questions about images
* 🤖 **Vision-Language AI** — Uses BLIP-VQA-Base for multimodal inference
* 🌐 **Interactive UI** — Built with Gradio
* 🚀 **Cloud Deployment** — Hosted on Hugging Face Spaces
* 🔌 **API Variants** — Includes multiple application/API implementations for experimentation
* 📝 **Image Captioning** — Includes captioning-related application variants

---

## 🧠 How Visual Question Answering Works

The system combines two types of input:

### Visual Input

The uploaded image provides the visual information.

### Language Input

The user provides a natural-language question.

These inputs are processed together by the vision-language model:

```text
              ┌──────────────┐
              │    Image     │
              └──────┬───────┘
                     │
                     │
              ┌──────▼───────┐
              │ BLIP-VQA-Base│
              └──────▲───────┘
                     │
              ┌──────┴───────┐
              │   Question   │
              └──────────────┘
                     │
                     ▼
                  Answer
```

Example:

```text
Image: 🐶

Question:
"What animal is in the image?"

Answer:
"Dog"
```

---

## 🏗️ Application Architecture

```text
                         User
                          │
                          ▼
                  ┌───────────────┐
                  │    Gradio     │
                  │ Web Interface │
                  └───────┬───────┘
                          │
                  Image + Question
                          │
                          ▼
                  ┌───────────────┐
                  │ BLIP-VQA-Base │
                  │ Vision-Language│
                  │     Model      │
                  └───────┬───────┘
                          │
                          ▼
                     Generated
                       Answer
                          │
                          ▼
                         User
```

---

## 🛠️ Technology Stack

| Technology                    | Purpose                     |
| ----------------------------- | --------------------------- |
| **BLIP-VQA-Base**             | Vision-language model       |
| **Hugging Face Transformers** | Model loading and inference |
| **Gradio**                    | Interactive web interface   |
| **Hugging Face Spaces**       | Application deployment      |
| **Python**                    | Application development     |

---

## 🌐 Live Demo

Try the application directly:

**🤗 Hugging Face Spaces**

https://huggingface.co/spaces/adnanphp/multimodal-ai

The deployed application provides an interactive interface for uploading an image and asking questions.

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/adnanphp/multimodal-ai.git
cd multimodal-ai
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

One of the working application implementations can be launched with:

```bash
python app_api_working.py
```

For the Hugging Face Spaces deployment:

```bash
python space_app.py
```

---

## 📁 Project Structure

```text
multimodal-ai/
│
├── app.py
├── app_api.py
├── app_api_simple.py
├── app_api_working.py
├── app_alt_endpoint.py
│
├── app_blip_base.py
├── app_caption.py
├── app_caption_working.py
│
├── app_light.py
├── app_local_fixed.py
├── app_local_tiny.py
├── app_vilt.py
│
├── space_app.py
│
├── image/
│   └── # Example / application images
│
├── .gradio/
│   └── # Gradio configuration
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Application Variants

The repository contains several implementations created during development and experimentation:

| File                 | Purpose                          |
| -------------------- | -------------------------------- |
| `app_api_working.py` | Working API implementation       |
| `space_app.py`       | Hugging Face Spaces application  |
| `app_blip_base.py`   | BLIP-based implementation        |
| `app_caption.py`     | Image captioning implementation  |
| `app_vilt.py`        | ViLT-based experimentation       |
| `app_local_fixed.py` | Local implementation             |
| `app_local_tiny.py`  | Lightweight local implementation |
| `app_light.py`       | Lightweight application variant  |

---

## 📝 Example Questions

The application can answer questions such as:

```text
"What is in this image?"

"How many people are there?"

"What color is the car?"

"Is this a cat or a dog?"

"What is the person doing?"

"What objects can you see?"
```

The quality of answers depends on the image, question, model capabilities, and visual information available in the input.

---

## 🔬 Multimodal AI Concepts Demonstrated

This project demonstrates practical experience with:

* 👁️ Computer vision
* 🗣️ Natural-language processing
* 🤖 Vision-language models
* 🔗 Multimodal inference
* 🧠 Transformer-based models
* 🖼️ Image understanding
* ❓ Visual Question Answering
* 📝 Image captioning
* 🌐 AI application development
* 🚀 Model deployment
* 🎨 Gradio interfaces
* 🤗 Hugging Face Spaces

---

## 🔮 Future Improvements

Potential extensions include:

* [ ] Add conversational multi-turn VQA
* [ ] Add image captioning as a separate mode
* [ ] Add OCR-based question answering
* [ ] Add object detection
* [ ] Add image similarity search
* [ ] Add multiple vision-language models
* [ ] Add response confidence estimation
* [ ] Add batch image processing
* [ ] Add REST API documentation
* [ ] Add automated testing
* [ ] Add Docker deployment
* [ ] Add model performance benchmarking

---

## 📜 License

This project is licensed under the **MIT License**.

---

## 👨‍💻 Author

**Adnan**

🔗 GitHub: [github.com/adnanphp](https://github.com/adnanphp)

---

## ⭐ Project Purpose

This project was built as a practical demonstration of **multimodal AI, computer vision, vision-language models, and AI application deployment**.

It connects image understanding with natural-language interaction through a simple, accessible interface.

> **See the image. Understand the question. Generate the answer.**
