
from pathlib import Path
from pypdf import PdfReader
from pypdf.errors import DependencyError, PdfReadError

from config import MAX_PDF_PAGES, MAX_PDF_SIZE_MB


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

    if pdf_path.stat().st_size > MAX_PDF_SIZE_MB * 1024 * 1024:
        raise ValueError(
            f"This PDF is larger than the {MAX_PDF_SIZE_MB} MB limit."
        )

    try:
        try:
            extracted_pages = _extract_pages(pdf_path, strict=True)

        except PdfReadError:
            # Many usable PDFs break small format rules.
            extracted_pages = _extract_pages(pdf_path, strict=False)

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


def _extract_pages(pdf_path, strict):
    """Return the pages that contain text."""

    # The context manager closes the file, which Windows needs before
    # the upload can be deleted.
    with open(pdf_path, "rb") as pdf_file:
        reader = PdfReader(pdf_file, strict=strict)

        if reader.is_encrypted:
            _unlock(reader)

        page_count = len(reader.pages)

        if page_count > MAX_PDF_PAGES:
            raise ValueError(
                f"This PDF has {page_count:,} pages. "
                f"The limit is {MAX_PDF_PAGES:,}."
            )

        extracted_pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except PdfReadError:
                raise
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

        return extracted_pages


def _unlock(reader):
    """Open PDFs that are encrypted but need no password to read."""

    try:
        unlocked = reader.decrypt("")

    except DependencyError as error:
        raise ValueError(
            "This PDF uses an encryption type that SolveAI cannot open. "
            "Please upload a copy saved without protection."
        ) from error

    if not unlocked:
        raise ValueError(
            "This PDF is password-protected. "
            "Please upload an unlocked PDF."
        )
