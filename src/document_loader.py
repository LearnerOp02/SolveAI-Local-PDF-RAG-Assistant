
from pathlib import Path
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def load_pdf(file_path):
    """
    Extract text from a PDF file, page by page.

    Returns:
        List of dictionaries containing page text,
        page number and source filename.
    """

    if not file_path:
        raise ValueError("No PDF file was provided.")

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if not pdf_path.is_file():
        raise ValueError("The provided path is not a file.")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if pdf_path.stat().st_size == 0:
        raise ValueError("The PDF file is empty.")

    try:
        reader = PdfReader(str(pdf_path), strict=True)

        if reader.is_encrypted:
            raise ValueError(
                "This PDF is password-protected. "
                "Please upload an unlocked PDF."
            )

        extracted_pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as error:
                raise ValueError(
                    f"Could not extract text from page "
                    f"{page_number}: {error}"
                ) from error

            text = text.strip()

            if text:
                extracted_pages.append({
                    "text": text,
                    "page": page_number,
                    "source": pdf_path.name
                })

        if not extracted_pages:
            raise ValueError(
                "No extractable text was found in this PDF. "
                "It may contain scanned images instead of selectable text."
            )

        return extracted_pages

    except (ValueError, FileNotFoundError):
        raise

    except (PdfReadError, OSError) as error:
        raise ValueError(
            f"Unable to read this PDF. "
            f"It may be corrupted or invalid: {error}"
        ) from error

    except Exception as error:
        raise RuntimeError(
            f"Unexpected error while processing "
            f"{pdf_path.name}: {error}"
        ) from error
