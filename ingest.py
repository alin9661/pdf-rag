"""PDF parsing with text, tables, and OCR fallback."""
import fitz  # PyMuPDF
import pdfplumber
import camelot
from PIL import Image
import pytesseract
import io
import csv
from typing import Dict, List
from config import OCR_DPI, TESSERACT_CMD

# Configure Tesseract if custom path provided
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


def _is_scanned(page: fitz.Page) -> bool:
    """
    Determine if a page is scanned (no extractable text).
    
    Args:
        page: PyMuPDF page object
        
    Returns:
        True if page appears to be scanned/image-only
    """
    return len(page.get_text("text").strip()) < 5


def _page_text_blocks(page: fitz.Page) -> List[Dict]:
    """
    Extract text blocks from a page.
    
    Args:
        page: PyMuPDF page object
        
    Returns:
        List of dictionaries with type, text, and bbox
    """
    # blocks contain bbox + text; sort=True improves natural reading order
    blocks = page.get_text("blocks", sort=True)
    out = []
    for block in blocks:
        # Block format: (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) >= 5:
            x0, y0, x1, y1, txt = block[:5]
            t = txt.strip()
            if t:
                out.append({
                    "type": "text",
                    "text": t,
                    "bbox": [x0, y0, x1, y1]
                })
    return out


def _page_ocr(page: fitz.Page) -> List[Dict]:
    """
    Perform OCR on a scanned page.
    
    Args:
        page: PyMuPDF page object
        
    Returns:
        List with single OCR text block
    """
    try:
        pix = page.get_pixmap(dpi=OCR_DPI)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        t = pytesseract.image_to_string(img)
        return [{"type": "ocr_text", "text": t.strip(), "bbox": None}]
    except Exception as e:
        print(f"OCR failed: {e}")
        return [{"type": "ocr_text", "text": "", "bbox": None}]


def parse_pdf(path: str) -> Dict:
    """
    Parse a PDF file extracting text, tables, and using OCR fallback.
    
    Args:
        path: Path to PDF file
        
    Returns:
        Dictionary with text_items and tables lists
    """
    doc = fitz.open(path)
    text_items: List[Dict] = []
    tables: List[Dict] = []
    
    # Extract text or OCR per page
    for pno, page in enumerate(doc):
        items = _page_ocr(page) if _is_scanned(page) else _page_text_blocks(page)
        for it in items:
            it["page"] = pno + 1
            it["source"] = path
            text_items.append(it)
    
    # Extract tables using Camelot (lattice first, then stream)
    try:
        cams = camelot.read_pdf(path, pages="all", flavor="lattice")
        if cams.n == 0:
            cams = camelot.read_pdf(path, pages="all", flavor="stream")
        
        for t in cams:
            rows = t.df.values.tolist()
            tables.append({
                "page": int(t.page),
                "source": path,
                "rows": rows
            })
    except Exception as e:
        print(f"Camelot failed, trying pdfplumber: {e}")
        # Fallback to pdfplumber
        try:
            with pdfplumber.open(path) as pdf:
                for pno, page in enumerate(pdf.pages, start=1):
                    tbl = page.extract_table()
                    if tbl:
                        tables.append({
                            "page": pno,
                            "source": path,
                            "rows": tbl
                        })
        except Exception as e2:
            print(f"pdfplumber also failed: {e2}")
    
    # Normalize tables to CSV strings
    for t in tables:
        sio = io.StringIO()
        csv.writer(sio).writerows(t["rows"])
        t["csv"] = sio.getvalue()
    
    return {"text_items": text_items, "tables": tables}