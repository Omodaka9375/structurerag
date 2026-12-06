"""Text file loader."""


def load_text_file(filepath: str, encoding: str = 'utf-8') -> str:
    """
    Load text content from a file.

    Args:
        filepath: Path to the text file
        encoding: File encoding (default: utf-8)

    Returns:
        File content as string
    """
    with open(filepath, 'r', encoding=encoding) as f:
        return f.read()
