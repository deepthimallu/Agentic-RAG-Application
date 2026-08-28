"""
Docling PDF Parser
Converts PDF documents to structured content using Docling.
Extracts text, tables, and metadata with high fidelity.
"""

import os
from pathlib import Path
from typing import Any

import structlog
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode

logger = structlog.get_logger(__name__)


class DoclingParser:
    """
    PDF parser using Docling for high-quality document extraction.

    Features:
    - Accurate text extraction with reading-order preservation
    - Table extraction with structure preservation
    - Image detection and captioning
    - Metadata extraction (titles, headings, pages)
    """

    def __init__(self):
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True           # Enable OCR for scanned PDFs
        pipeline_options.do_table_structure = True  # Extract table structure
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE
        pipeline_options.images_scale = 2.0      # High-res image extraction

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        logger.info("DoclingParser initialized with OCR and table extraction enabled")

    def parse(self, file_path: str) -> dict[str, Any]:
        """
        Parse a PDF file and return structured content.

        Args:
            file_path: Absolute path to the PDF file

        Returns:
            dict with:
                - pages: list of page content
                - tables: extracted tables
                - metadata: document metadata
                - full_text: concatenated full text
                - elements: structured content elements
        """
        logger.info("Parsing PDF with Docling", file_path=file_path)

        result = self.converter.convert(file_path)
        doc = result.document

        # Extract structured elements
        pages = []
        tables = []
        elements = []

        # Process document content
        markdown_content = doc.export_to_markdown()
        full_text = doc.export_to_text()

        # Extract pages
        for page_no, page in enumerate(doc.pages, start=1):
            page_text = ""
            page_elements = []

            for element, level in doc.iterate_items():
                # Collect elements with page info
                try:
                    if hasattr(element, 'prov') and element.prov:
                        for prov in element.prov:
                            if hasattr(prov, 'page_no') and prov.page_no == page_no:
                                text = element.text if hasattr(element, 'text') else str(element)
                                page_text += text + "\n"
                                page_elements.append({
                                    "type": type(element).__name__,
                                    "text": text,
                                    "page": page_no,
                                })
                except Exception:
                    pass

            pages.append({
                "page_num": page_no,
                "text": page_text,
                "elements": page_elements,
            })

        # Extract tables separately for metadata
        for element, level in doc.iterate_items():
            elem_type = type(element).__name__
            if "Table" in elem_type:
                try:
                    tables.append({
                        "type": "table",
                        "text": element.export_to_markdown() if hasattr(element, 'export_to_markdown') else str(element),
                        "markdown": element.export_to_markdown() if hasattr(element, 'export_to_markdown') else "",
                    })
                except Exception:
                    pass

        # Build elements list for semantic chunking
        current_section = "Introduction"
        for element, level in doc.iterate_items():
            try:
                elem_type = type(element).__name__
                text = element.text if hasattr(element, 'text') else str(element)

                if not text or not text.strip():
                    continue

                # Update section tracking from headings
                if "Section" in elem_type or "Heading" in elem_type or "Title" in elem_type:
                    current_section = text.strip()

                # Get page number
                page_num = 1
                if hasattr(element, 'prov') and element.prov:
                    for prov in element.prov:
                        if hasattr(prov, 'page_no'):
                            page_num = prov.page_no
                            break

                elements.append({
                    "type": elem_type,
                    "text": text.strip(),
                    "section": current_section,
                    "page": page_num,
                    "level": level,
                    "is_table": "Table" in elem_type,
                    "is_heading": any(h in elem_type for h in ["Section", "Heading", "Title"]),
                })
            except Exception as e:
                logger.debug("Skipping element", error=str(e))
                continue

        # Extract document metadata
        metadata = {
            "num_pages": len(doc.pages),
            "num_tables": len(tables),
            "num_elements": len(elements),
            "filename": os.path.basename(file_path),
        }

        # Try to extract title
        try:
            for element, _ in doc.iterate_items():
                if "Title" in type(element).__name__ and hasattr(element, 'text'):
                    metadata["title"] = element.text
                    break
        except Exception:
            pass

        logger.info(
            "PDF parsed successfully",
            num_pages=metadata["num_pages"],
            num_tables=len(tables),
            num_elements=len(elements),
        )

        return {
            "pages": pages,
            "tables": tables,
            "elements": elements,
            "metadata": metadata,
            "full_text": full_text,
            "markdown": markdown_content,
        }
