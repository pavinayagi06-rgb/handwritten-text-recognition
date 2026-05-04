import streamlit as st
import os
import sys
from PIL import Image
from fpdf import FPDF
import base64
from io import BytesIO

# Add the parent directory to sys.path so we can import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.image_processing import enhance_image
from model.ocr_engine import OCREngine

# Set up Streamlit page config
st.set_page_config(
    page_title="Handwritten Text Recognition System",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State variables
if 'history' not in st.session_state:
    st.session_state['history'] = []

# Initialize OCR Engine once per session using st.cache_resource
@st.cache_resource
def load_ocr_engine():
    engine = OCREngine()
    engine.load_model()
    return engine

def create_pdf(text_content):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    # Handle potentially problematic characters
    clean_text = text_content.encode('latin-1', 'replace').decode('latin-1')
    pdf.multi_cell(0, 10, txt=clean_text)
    return bytes(pdf.output())

def main():
    st.title("🧠 AI-Based Handwritten Text Recognition")
    st.markdown("Convert handwritten text images into editable digital text using State-of-the-Art Neural Networks.")

    # --- SIDEBAR: HISTORY & SETTINGS ---
    with st.sidebar:
        st.header("⚙️ Settings")
        st.info("💡 **Tip:** Use the settings menu in the top right corner to toggle Light/Dark Mode.")
        
        st.divider()
        st.header("🧾 Session History")
        if not st.session_state['history']:
            st.write("No processed images yet.")
        else:
            for idx, item in enumerate(reversed(st.session_state['history'])):
                with st.expander(f"Result {len(st.session_state['history']) - idx}"):
                    st.image(item['image'], use_column_width=True)
                    st.text_area(f"Text {idx}", value=item['text'], height=100, disabled=True, key=f"hist_{idx}")

    # --- MAIN CONTENT ---
    # File Uploader
    uploaded_files = st.file_uploader(
        "📤 Upload Handwritten Images (JPG, PNG)", 
        type=['jpg', 'jpeg', 'png'], 
        accept_multiple_files=True
    )

    if uploaded_files:
        st.write(f"**{len(uploaded_files)} file(s) uploaded.**")
        
        try:
            # Load model status
            with st.spinner("Loading AI Model (this may take a moment on first run)..."):
                ocr_engine = load_ocr_engine()
        except Exception as e:
            st.error(f"Failed to load OCR Model: {str(e)}")
            return

        for idx, uploaded_file in enumerate(uploaded_files):
            st.markdown(f"### File {idx+1}: `{uploaded_file.name}`")
            st.divider()
            
            # Load original image
            original_image = Image.open(uploaded_file).convert("RGB")
            
            # State variables for this specific file
            if f"enhanced_{idx}" not in st.session_state:
                st.session_state[f"enhanced_{idx}"] = original_image
            if f"text_{idx}" not in st.session_state:
                st.session_state[f"text_{idx}"] = ""
            if f"has_extracted_{idx}" not in st.session_state:
                st.session_state[f"has_extracted_{idx}"] = False
                
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 🖼️ Image Preview")
                st.image(st.session_state[f"enhanced_{idx}"], caption="Current Image", use_column_width=True)
                
                # Processing Controls
                st.markdown("#### ⚙️ Controls")
                col_btn1, col_btn2 = st.columns(2)
                
                with col_btn1:
                    if st.button("✨ Enhance Image", key=f"btn_enhance_{idx}"):
                        with st.spinner("Applying image processing..."):
                            enhanced = enhance_image(original_image)
                            st.session_state[f"enhanced_{idx}"] = enhanced
                            st.rerun()
                            
                with col_btn2:
                    if st.button("🔍 Extract Text", type="primary", key=f"btn_extract_{idx}"):
                        with st.spinner("Extracting handwritten text using Neural Network..."):
                            extracted_text = ocr_engine.extract_text(st.session_state[f"enhanced_{idx}"])
                            st.session_state[f"text_{idx}"] = extracted_text
                            st.session_state[f"has_extracted_{idx}"] = True
                            
                            # Save to history
                            st.session_state['history'].append({
                                'image': st.session_state[f"enhanced_{idx}"],
                                'text': extracted_text
                            })
                            st.rerun()
                            
            with col2:
                st.markdown("#### 📄 Extracted Text Output")
                if st.session_state[f"has_extracted_{idx}"]:
                    # Display Accuracy/Confidence (Simulated for TrOCR without deep logit analysis)
                    st.success("✅ Extraction Complete!")
                    
                    if not st.session_state[f"text_{idx}"].strip():
                        st.warning("⚠️ No text could be detected. Try clicking 'Enhance Image' or upload a clearer/larger handwritten image.")
                    
                    # Editable text area
                    edited_text = st.text_area(
                        "Review and Edit Text:", 
                        value=st.session_state[f"text_{idx}"], 
                        height=250,
                        key=f"text_area_{idx}"
                    )
                    
                    st.markdown("#### 📥 Export")
                    export_col1, export_col2 = st.columns(2)
                    
                    with export_col1:
                        # Download as TXT
                        st.download_button(
                            label="Download as .txt",
                            data=edited_text,
                            file_name=f"extracted_{uploaded_file.name}.txt",
                            mime="text/plain",
                            key=f"dl_txt_{idx}"
                        )
                        
                    with export_col2:
                        # Download as PDF
                        pdf_bytes = create_pdf(edited_text)
                        st.download_button(
                            label="Download as .pdf",
                            data=pdf_bytes,
                            file_name=f"extracted_{uploaded_file.name}.pdf",
                            mime="application/pdf",
                            key=f"dl_pdf_{idx}"
                        )
                else:
                    st.info("Click 'Extract Text' to process the image.")
                    
if __name__ == "__main__":
    main()
