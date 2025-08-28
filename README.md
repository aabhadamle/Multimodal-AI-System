# CogniAssist – Multi-Modal AI Assistant

**CogniAssist** is an intelligent assistant capable of understanding and responding to **text**, **voice**, and **image** inputs.  
It integrates multiple AI models to provide **chat**, **speech recognition**, **image captioning**, **visual question answering**, and **image similarity** features — all in a single Streamlit app.

---

## 🚀 Features
- **💬 Text Chat** — Chat with AI models via [Ollama](https://ollama.com/) integration.
- **🎤 Voice Input** — Record or upload audio and get instant transcription + AI response.
- **🖼️ Image Captioning** — Use BLIP to generate captions for uploaded images.
- **❓ Visual Question Answering** — Ask questions about an image and get detailed answers.
- **🔍 Image Similarity Search** — Find related images using CLIP embeddings.
- **📊 Image Metadata Analysis** — Extract details from images for further analysis.

---

## 📂 Project Structure
```
CogniAssist/
├── app_simple.py         # Main Streamlit app (multi-modal UI)
├── blip_utils.py         # BLIP model utilities
├── clip_utils.py         # CLIP model utilities
├── multimodal_start.py   # ChromaDB + embeddings setup
├── simple_chat_utils.py  # Chat + sentiment analysis
├── speech_utils.py       # Speech-to-text processing
├── pyproject.toml        # Poetry project config
├── uv.lock               # Locked dependency versions
├── attached_assets/      # Static assets
│   └── screenshots/      # App screenshots
├── data/                 # Dataset files
├── image_search/         # Image search assets
├── images/               # Image examples
└── replit/               # Replit configuration
```

---

## ⚙️ Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/aabhadamle/cogniassist.git
cd cogniassist
```

### 2️⃣ Create and activate a virtual environment
```bash
python -m venv venv
source venv/bin/activate    # macOS / Linux
venv\Scripts\activate       # Windows
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Start Ollama
Download and install [Ollama](https://ollama.com/download), then start the Ollama service:
```bash
ollama serve
```
This will keep Ollama running in the background and ready to handle requests from CogniAssist.

---

## ▶️ Usage
Run the main Streamlit app:
```bash
streamlit run app_simple.py
```
Once running, open your browser and navigate to:
```
http://localhost:8501
```

---



## 📦 Requirements
Your `requirements.txt` should contain:
```
streamlit
ollama
SpeechRecognition
pydub
Pillow
torch
transformers
chromadb
open-clip-torch
requests

```

---

## 🧠 Models Used
* **Ollama (LLaMA)** — Text chat.
* **BLIP** — Image captioning & VQA.
* **CLIP** — Image-text similarity.
* **SpeechRecognition** — Voice transcription.

---

## 📜 License
MIT License — feel free to use, modify, and distribute.

---

## 👨‍💻 Author
Developed by **CogniAssist Team**
