# 🧠 AI-Based Handwritten Text Recognition System

A complete, production-ready desktop/web application that converts handwritten text images into editable digital text using State-of-the-Art Neural Networks.

## 🚀 Features
- **Neural Network OCR**: Uses Microsoft's `TrOCR` (Transformer-based Optical Character Recognition) to achieve state-of-the-art accuracy on handwritten text.
- **Image Enhancement**: Integrated OpenCV pipeline (Denoising, CLAHE contrast enhancement, Adaptive Thresholding) to preprocess images before passing them to the model.
- **Modern UI**: Streamlit-based web interface with Dark/Light mode toggle, Drag-and-drop file upload, and a responsive layout.
- **Batch Processing**: Upload multiple images and process them sequentially.
- **Export Options**: Edit extracted text and download it as `.txt` or `.pdf`.
- **History Panel**: View previously processed images and extractions in the sidebar.

## 🛠️ Technology Stack
- **Python 3.8+**
- **Streamlit** (UI Framework)
- **PyTorch** & **Transformers** (Neural Network Backend)
- **OpenCV** & **Pillow** (Image Processing)
- **fpdf2** (PDF Generation)

## ⚙️ How to Setup and Run

### Automatic Setup (Windows)
1. Double-click the `setup_and_run.bat` file in this directory.
2. The script will automatically:
   - Create a Python virtual environment (`venv`).
   - Install all required libraries from `requirements.txt`.
   - Launch the Streamlit application in your default web browser.

> **Note**: The first time you click "Extract Text", the application will download the `microsoft/trocr-base-handwritten` model from Hugging Face. This is approximately ~1.3GB. It will be cached locally for all future runs.

### Manual Setup (Linux/Mac/Windows)
1. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
2. Activate the virtual environment:
   - Windows: `venv\Scripts\activate`
   - Linux/Mac: `source venv/bin/activate`
3. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the application:
   ```bash
   streamlit run app/app.py
   ```

## 🧠 How the Neural Network Works
This system uses **TrOCR (Transformer-based Optical Character Recognition)**.
Unlike traditional OCR systems (like Tesseract) which rely on hidden Markov models or simple CNNs, TrOCR uses an **Encoder-Decoder Transformer Architecture**:
1. **Vision Encoder**: A pre-trained image transformer (DeiT) that takes the image patches and understands the visual structure of the handwriting.
2. **Text Decoder**: A pre-trained language model (RoBERTa) that receives the visual embeddings and auto-regressively predicts the text characters, utilizing its deep understanding of language context to correct ambiguities in messy handwriting.

## 📁 Project Structure
- `/app`: Contains `app.py` (Streamlit UI).
- `/model`: Contains `ocr_engine.py` (TrOCR logic).
- `/utils`: Contains `image_processing.py` (OpenCV enhancement pipeline).
- `/data/sample_images`: A place to store test images.
