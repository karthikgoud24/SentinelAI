"""
OCR extraction for images and scanned PDFs using Tesseract (via pytesseract).
Kept as a single, simple backend for the starter kit — EasyOCR/PaddleOCR can be
plugged in later behind the same extract_text_from_image(path) signature.
"""
from PIL import Image
import pytesseract
import tempfile
from pathlib import Path


def extract_text_from_image(image_path: str) -> str:
    """OCR a single image file (PNG/JPEG/WEBP/TIFF) and return raw text."""
    img = Image.open(image_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    text = pytesseract.image_to_string(img)
    return text.strip()


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a PDF: try native text layer first, fall back to OCR per page."""
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    full_text = []
    try:
        for page in doc:
            text = page.get_text().strip()
            if text:
                full_text.append(text)
            else:
                # scanned page with no text layer -> rasterize and OCR
                pix = page.get_pixmap(dpi=200)
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                        tmp_path = tmp.name
                    pix.save(tmp_path)
                    full_text.append(extract_text_from_image(tmp_path))
                finally:
                    if tmp_path:
                        Path(tmp_path).unlink(missing_ok=True)
        return "\n".join(full_text).strip()
    finally:
        doc.close()
