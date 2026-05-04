import torch
import easyocr
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OCREngine:
    def __init__(self):
        self.reader = None
        self.is_loaded = False

    def load_model(self):
        """Loads the EasyOCR model."""
        if self.is_loaded:
            return

        import io
        import sys
        from contextlib import redirect_stdout, redirect_stderr

        try:
            logger.info("Loading EasyOCR model... This might download weights on first run.")
            
            # Suppress console output during model download to avoid Windows charmap 
            # encoding errors when tqdm tries to print unicode progress bars (█).
            f = io.StringIO()
            with redirect_stdout(f), redirect_stderr(f):
                self.reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
                
            self.is_loaded = True
            logger.info(f"EasyOCR Model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load EasyOCR model: {e}")
            raise e

    def extract_text(self, image_pil):
        """
        Extracts text from a PIL Image using EasyOCR.
        Supports full-page documents and paragraphs.
        """
        if not self.is_loaded:
            self.load_model()

        # Convert PIL Image to Numpy array (EasyOCR requirement)
        image_np = np.array(image_pil)

        # Generate text. 'paragraph=True' combines lines into blocks.
        # 'detail=0' returns just the text strings instead of bounding boxes.
        results = self.reader.readtext(image_np, detail=0, paragraph=True)
        
        generated_text = "\n\n".join(results)
        
        return generated_text.strip()
