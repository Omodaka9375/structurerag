"""PDF file loader."""


def load_pdf(filepath: str) -> str:
    """
    Load text content from a PDF file.

    Requires pdfplumber or PyPDF2 to be installed. The first that is present is
    used; pdfplumber is preferred because it preserves layout better.

    Args:
        filepath: Path to the PDF file

    Returns:
        Extracted text content
    """
    try:
        import pdfplumber
        with pdfplumber.open(filepath) as pdf:
            return "\n\n".join(page.extract_text() or "" for page in pdf.pages)
    except ImportError:
        pass

    try:
        import PyPDF2
        with open(filepath, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        pass

    raise ImportError(
        "No PDF library found. Install one of:\n"
        "  pip install pdfplumber\n"
        "  pip install PyPDF2"
    )
