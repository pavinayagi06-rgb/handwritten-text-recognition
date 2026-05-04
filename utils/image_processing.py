import cv2
import numpy as np
from PIL import Image

def enhance_image(image_pil):
    """
    Enhances a handwritten text image for better OCR accuracy.
    Expects a PIL Image and returns a PIL Image.
    """
    # Convert PIL Image to OpenCV format (numpy array)
    image_cv = np.array(image_pil)
    
    # Convert RGB to BGR (OpenCV uses BGR)
    if len(image_cv.shape) == 3 and image_cv.shape[2] == 3:
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGB2BGR)

    # 1. Grayscale conversion
    gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

    # 2. Noise removal
    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)

    # 3. Contrast enhancement using CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast_enhanced = clahe.apply(denoised)

    # 4. Adaptive Thresholding (Binarization) to separate text from background
    # We use a slight Gaussian blur before thresholding to smooth out artifacts
    blurred = cv2.GaussianBlur(contrast_enhanced, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    # Convert back to PIL Image (RGB) for Streamlit display and model processing
    enhanced_pil = Image.fromarray(cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB))
    
    return enhanced_pil
