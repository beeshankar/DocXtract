# DocXtract

**DocXtract** is a Python toolkit for extracting text, images, and running OCR and chat-based processing on PDF files. It provides various approaches using libraries like PyMuPDF and PDFMiner, as well as advanced methods for chunking document content or integrating conversational models.

## Repository Structure

| File                                 | Purpose                                                                | How to Test                                  |
|---------------------------------------|------------------------------------------------------------------------|----------------------------------------------|
| `4llm-pymupdf.py`                     | Extracts text and data from PDFs using PyMuPDF, possibly with large language model integration for content analysis. | Run: `python 4llm-pymupdf.py <input.pdf>`    |
| `PyMuPDF2txt.py`                      | Basic text extraction from PDFs using the PyMuPDF library; outputs text. | Run: `python PyMuPDF2txt.py <input.pdf>`     |
| `app.py`                             | Main application entry (could serve as API or GUI for DocXtract, depending on repo evolution). | Run: `python app.py` (see help for options)  |
| `pdf_image_chunks.py`                 | Processes PDFs to extract image-based chunks; helpful for image-oriented information extraction. | Run: `python pdf_image_chunks.py <input.pdf>`|
| `pdfminer_chat_ocr.py`                | Combines PDFMiner for text extraction with OCR and chat-like responses on extracted content. | Run: `python pdfminer_chat_ocr.py <input.pdf>`|
| `py-ocr-chat.py`                      | Runs OCR on images within PDFs and provides chat-like Q&A capabilities. | Run: `python py-ocr-chat.py <input.pdf>`     |
| `py-ocr-improved.py` & `py_ocr_improved.py` | Improved versions of OCR with advanced image/text handling; might be functionally similar or alternatives. | Run: `python py-ocr-improved.py <input.pdf>` |
| `pychunks.py`                         | Chunks PDF documents for processing/embedding/analysis, useful for splitting large docs. | Run: `python pychunks.py <input.pdf>`        |
| `requirements.txt`                    | Lists Python dependencies—install these first!                          | Run: `pip install -r requirements.txt`       |

## Setup

1. Ensure you have Python 3.x installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Most scripts are run using:
```bash
python <script> <your-pdf-file.pdf>
```
Check inside each script for extra arguments or options.

## Notes

- For OCR features, make sure you have Tesseract or other OCR backends installed and in your path.
- Some files may require internet access (e.g., for LLM/chat integrations).
- Refer to each script’s comments/code for further custom options.

---

Enjoy using DocXtract!
