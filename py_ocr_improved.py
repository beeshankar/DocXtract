import pymupdf4llm
import pymupdf
from pathlib import Path
import argparse
import json
import os
import requests
from typing import List, Dict, Tuple
import re

# OCR imports (optional)
try:
    import pytesseract
    from PIL import Image, ImageEnhance, ImageFilter
    import cv2
    import numpy as np
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("⚠️  Warning: OCR dependencies not available.")
    print("   Install with: pip install pytesseract pillow opencv-python numpy")

def setup_output_dirs(pdf_path):
    """Create output directory structure for extracted content."""
    pdf_file = Path(pdf_path)
    base_dir = pdf_file.parent / f"ocr-improved-{pdf_file.stem}"
    base_dir.mkdir(exist_ok=True)
    
    chunks_dir = base_dir / "chunks"
    chunks_dir.mkdir(exist_ok=True)
    
    return base_dir, chunks_dir

def preprocess_image_for_ocr(image_path: str, output_path: str = None) -> str:
    """
    Preprocess image to improve OCR accuracy.
    - Converts to grayscale
    - Increases contrast
    - Denoises
    - Sharpens
    - Applies adaptive thresholding
    
    Args:
        image_path: Path to input image
        output_path: Optional path to save preprocessed image
    
    Returns:
        str: Path to preprocessed image
    """
    try:
        # Read image with OpenCV
        img = cv2.imread(image_path)
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # Increase contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        contrast = clahe.apply(denoised)
        
        # Apply adaptive thresholding for better text detection
        thresh = cv2.adaptiveThreshold(
            contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to clean up
        kernel = np.ones((1, 1), np.uint8)
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Save preprocessed image
        if output_path is None:
            output_path = image_path.replace('.', '_processed.')
        
        cv2.imwrite(output_path, morph)
        return output_path
        
    except Exception as e:
        print(f"   Warning: Preprocessing failed ({str(e)}), using original image")
        return image_path

def perform_ocr_on_image(image_path: str, preprocess: bool = True, 
                        detect_tables: bool = True) -> Dict[str, any]:
    """
    Perform advanced OCR on an image file with layout analysis.
    
    Args:
        image_path: Path to the image file
        preprocess: Whether to preprocess image before OCR
        detect_tables: Whether to attempt table detection
    
    Returns:
        dict: Contains 'text', 'layout_text', 'confidence', and 'has_table'
    """
    if not OCR_AVAILABLE:
        return {
            'text': "[OCR not available - install pytesseract, pillow, opencv-python, and numpy]",
            'layout_text': "",
            'confidence': 0,
            'has_table': False
        }
    
    try:
        # Preprocess image if enabled
        processed_path = image_path
        if preprocess:
            processed_path = preprocess_image_for_ocr(image_path)
        
        image = Image.open(processed_path)
        
        # Method 1: Basic OCR with layout preservation
        # Using PSM 6 (Assume a single uniform block of text)
        custom_config = r'--oem 3 --psm 6'
        text_basic = pytesseract.image_to_string(image, config=custom_config)
        
        # Method 2: OCR with detailed layout information (hOCR)
        # This preserves positioning and structure
        custom_config_layout = r'--oem 3 --psm 6'
        text_layout = pytesseract.image_to_string(image, config=custom_config_layout)
        
        # Method 3: Get data with bounding boxes for better layout understanding
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        
        # Reconstruct text with better spacing based on layout
        structured_text = reconstruct_text_with_layout(data)
        
        # Get confidence score
        confidences = [int(conf) for conf in data['conf'] if conf != '-1']
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        
        # Detect if image might contain a table
        has_table = detect_table_structure(data)
        
        # If table detected, try to format it better
        if has_table and detect_tables:
            table_text = extract_table_structure(data)
            if table_text:
                structured_text = table_text
        
        return {
            'text': text_basic.strip(),
            'layout_text': structured_text.strip(),
            'confidence': avg_confidence,
            'has_table': has_table
        }
        
    except Exception as e:
        return {
            'text': f"[OCR Error: {str(e)}]",
            'layout_text': "",
            'confidence': 0,
            'has_table': False
        }

def reconstruct_text_with_layout(ocr_data: Dict) -> str:
    """
    Reconstruct text from OCR data preserving layout and spacing.
    
    Args:
        ocr_data: Output from pytesseract.image_to_data
    
    Returns:
        str: Reconstructed text with proper layout
    """
    lines = {}
    
    # Group words by line (using y-coordinate)
    for i, text in enumerate(ocr_data['text']):
        if text.strip():
            conf = int(ocr_data['conf'][i])
            if conf > 30:  # Only include text with reasonable confidence
                top = ocr_data['top'][i]
                left = ocr_data['left'][i]
                
                # Group by line (allow some vertical tolerance)
                line_key = top // 10  # Group words within 10 pixels vertically
                
                if line_key not in lines:
                    lines[line_key] = []
                
                lines[line_key].append((left, text, conf))
    
    # Sort lines vertically and words horizontally
    result_lines = []
    for line_key in sorted(lines.keys()):
        words = sorted(lines[line_key], key=lambda x: x[0])  # Sort by left position
        
        # Reconstruct line with proper spacing
        line_text = ""
        prev_right = 0
        for left, text, conf in words:
            # Add spaces based on horizontal distance
            if prev_right > 0:
                gap = left - prev_right
                if gap > 50:  # Large gap - probably a column separator
                    line_text += " | "
                elif gap > 20:  # Medium gap - tab/multiple spaces
                    line_text += "  "
                else:  # Small gap - single space
                    line_text += " "
            
            line_text += text
            # Estimate word width (rough approximation)
            prev_right = left + len(text) * 10
        
        result_lines.append(line_text.strip())
    
    return "\n".join(result_lines)

def detect_table_structure(ocr_data: Dict) -> bool:
    """
    Detect if OCR data likely contains a table.
    
    Args:
        ocr_data: Output from pytesseract.image_to_data
    
    Returns:
        bool: True if table structure detected
    """
    if not ocr_data['text']:
        return False
    
    # Count vertical alignment patterns
    x_positions = {}
    for i, text in enumerate(ocr_data['text']):
        if text.strip() and int(ocr_data['conf'][i]) > 30:
            left = ocr_data['left'][i]
            # Group by column (within 20 pixels)
            col_key = left // 20
            x_positions[col_key] = x_positions.get(col_key, 0) + 1
    
    # If multiple columns with multiple entries, likely a table
    columns_with_multiple_entries = sum(1 for count in x_positions.values() if count > 2)
    
    return columns_with_multiple_entries >= 2

def extract_table_structure(ocr_data: Dict) -> str:
    """
    Extract table structure from OCR data and format as markdown table.
    
    Args:
        ocr_data: Output from pytesseract.image_to_data
    
    Returns:
        str: Markdown formatted table or empty string
    """
    try:
        # Group text by rows (y-coordinate) and columns (x-coordinate)
        rows = {}
        
        for i, text in enumerate(ocr_data['text']):
            if text.strip() and int(ocr_data['conf'][i]) > 30:
                top = ocr_data['top'][i]
                left = ocr_data['left'][i]
                
                row_key = top // 15  # Group by row
                col_key = left // 50  # Group by column
                
                if row_key not in rows:
                    rows[row_key] = {}
                
                if col_key not in rows[row_key]:
                    rows[row_key][col_key] = []
                
                rows[row_key][col_key].append(text)
        
        if len(rows) < 2:  # Need at least 2 rows for a table
            return ""
        
        # Build markdown table
        table_lines = []
        sorted_rows = sorted(rows.keys())
        
        for idx, row_key in enumerate(sorted_rows):
            row = rows[row_key]
            sorted_cols = sorted(row.keys())
            cells = [" ".join(row[col]) for col in sorted_cols]
            table_lines.append("| " + " | ".join(cells) + " |")
            
            # Add header separator after first row
            if idx == 0:
                table_lines.append("| " + " | ".join(["---"] * len(cells)) + " |")
        
        return "\n".join(table_lines)
        
    except Exception as e:
        return ""

def extract_text_from_pdf_page(pdf_path: str, page_num: int) -> str:
    """
    Extract text directly from PDF page using PyMuPDF with better layout preservation.
    
    Args:
        pdf_path: Path to PDF file
        page_num: Page number (0-indexed)
    
    Returns:
        str: Extracted text with layout
    """
    try:
        doc = pymupdf.open(pdf_path)
        page = doc[page_num]
        
        # Extract text with layout preservation
        # Using 'dict' mode gives us more structured data
        blocks = page.get_text("dict")["blocks"]
        
        text_parts = []
        for block in blocks:
            if "lines" in block:  # Text block
                for line in block["lines"]:
                    line_text = ""
                    for span in line["spans"]:
                        line_text += span["text"] + " "
                    text_parts.append(line_text.strip())
        
        doc.close()
        return "\n".join(text_parts)
        
    except Exception as e:
        return ""

def process_images_with_ocr(images_dir: Path, ocr_dir: Path, pdf_path: str = None) -> Dict[str, Dict]:
    """
    Process all images in the images directory with enhanced OCR.
    
    Args:
        images_dir: Directory containing extracted images
        ocr_dir: Directory to save OCR results
        pdf_path: Optional path to PDF for extracting native text
    
    Returns:
        dict: Mapping of image filename to OCR result dict
    """
    ocr_results = {}
    
    if not images_dir.exists():
        return ocr_results
    
    ocr_dir.mkdir(exist_ok=True)
    
    # Process all image files
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    image_files = [f for f in images_dir.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        return ocr_results
    
    print(f"\n🔍 Processing {len(image_files)} images with enhanced OCR...")
    
    for img_file in image_files:
        print(f"   Processing: {img_file.name}...", end=' ')
        
        # Perform enhanced OCR
        ocr_result = perform_ocr_on_image(str(img_file), preprocess=True, detect_tables=True)
        
        # Use layout-aware text if available
        ocr_text = ocr_result['layout_text'] if ocr_result['layout_text'] else ocr_result['text']
        
        # Format OCR result
        formatted_result = f"OCR Text from: {img_file.name}\n"
        formatted_result += "="*80 + "\n"
        formatted_result += f"Confidence: {ocr_result['confidence']:.1f}%\n"
        formatted_result += f"Contains Table: {'Yes' if ocr_result['has_table'] else 'No'}\n"
        formatted_result += "="*80 + "\n\n"
        formatted_result += ocr_text
        
        # Save OCR result
        ocr_filename = img_file.stem + '_ocr.txt'
        ocr_filepath = ocr_dir / ocr_filename
        
        with open(ocr_filepath, 'w', encoding='utf-8') as f:
            f.write(formatted_result)
        
        ocr_results[img_file.name] = ocr_result
        
        status = f"✓ ({len(ocr_text)} chars, conf: {ocr_result['confidence']:.0f}%"
        if ocr_result['has_table']:
            status += ", table detected"
        status += ")"
        print(status)
    
    print(f"✅ OCR complete! Saved to: {ocr_dir}")
    return ocr_results

def enhance_markdown_with_ocr(markdown_text: str, ocr_results: Dict[str, Dict], 
                               images_dir: Path) -> str:
    """
    Enhance markdown by adding OCR text near image references.
    
    Args:
        markdown_text: Original markdown text
        ocr_results: Dictionary mapping image filenames to OCR result dicts
        images_dir: Path to images directory
    
    Returns:
        str: Enhanced markdown with OCR text
    """
    if not ocr_results:
        return markdown_text
    
    # Find all image references in markdown
    image_pattern = r'!\[([^\]]*)\]\(([^)]+)\)'
    
    def replace_image(match):
        alt_text = match.group(1)
        image_path = match.group(2)
        
        # Extract filename from path
        image_filename = Path(image_path).name
        
        # Check if we have OCR for this image
        if image_filename in ocr_results:
            ocr_result = ocr_results[image_filename]
            ocr_text = ocr_result['layout_text'] if ocr_result['layout_text'] else ocr_result['text']
            
            # Only add OCR if there's meaningful text
            if ocr_text and len(ocr_text.strip()) > 10:
                # Create enhanced markdown with OCR text
                enhanced = f"{match.group(0)}\n\n"
                
                if ocr_result['has_table']:
                    enhanced += f"**📊 Table/Chart Data (OCR - Confidence: {ocr_result['confidence']:.0f}%):**\n\n"
                else:
                    enhanced += f"**📄 Image Text (OCR - Confidence: {ocr_result['confidence']:.0f}%):**\n\n"
                
                # Truncate very long text
                display_text = ocr_text[:1000] + '\n...(truncated)' if len(ocr_text) > 1000 else ocr_text
                enhanced += f"{display_text}\n\n"
                enhanced += "---\n"
                return enhanced
        
        return match.group(0)
    
    enhanced_markdown = re.sub(image_pattern, replace_image, markdown_text)
    return enhanced_markdown

def enhance_chunks_with_ocr(chunks: List[Dict], ocr_results: Dict[str, Dict]) -> List[Dict]:
    """
    Enhance chunks by adding OCR text from images with layout information.
    
    Args:
        chunks: List of chunk dictionaries
        ocr_results: Dictionary mapping image filenames to OCR result dicts
    
    Returns:
        list: Enhanced chunks with OCR data
    """
    enhanced_chunks = []
    
    for chunk in chunks:
        enhanced_chunk = chunk.copy()
        text = chunk.get('text', '')
        
        # Find image references in this chunk
        image_pattern = r'!\[([^\]]*)\]\(([^)]+)\)'
        matches = re.findall(image_pattern, text)
        
        if matches and ocr_results:
            # Collect OCR text for images in this chunk
            chunk_ocr_texts = []
            for alt_text, image_path in matches:
                image_filename = Path(image_path).name
                if image_filename in ocr_results:
                    ocr_result = ocr_results[image_filename]
                    ocr_text = ocr_result['layout_text'] if ocr_result['layout_text'] else ocr_result['text']
                    
                    if ocr_text and len(ocr_text.strip()) > 10:
                        content_type = "Table/Chart" if ocr_result['has_table'] else "Image"
                        chunk_ocr_texts.append(
                            f"\n[{content_type}: {image_filename} - Confidence: {ocr_result['confidence']:.0f}%]\n{ocr_text}"
                        )
            
            # Append OCR text to chunk
            if chunk_ocr_texts:
                enhanced_chunk['text'] = text + "\n\n" + "\n".join(chunk_ocr_texts)
                enhanced_chunk['has_ocr'] = True
                enhanced_chunk['ocr_confidence'] = sum(
                    ocr_results[Path(img_path).name]['confidence'] 
                    for _, img_path in matches 
                    if Path(img_path).name in ocr_results
                ) / len(matches)
        
        enhanced_chunks.append(enhanced_chunk)
    
    return enhanced_chunks

def save_markdown(content, filepath):
    """Save markdown content to a file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✓ Saved markdown to: {filepath}")

def save_chunks_as_json(chunks, filepath):
    """Save chunks as JSON for easy parsing."""
    serializable_chunks = []
    for chunk in chunks:
        serializable_chunk = {
            'text': chunk.get('text', ''),
            'metadata': {},
            'has_ocr': chunk.get('has_ocr', False),
            'ocr_confidence': chunk.get('ocr_confidence', 0)
        }
        metadata = chunk.get('metadata', {})
        for key, value in metadata.items():
            if hasattr(value, '__dict__'):
                serializable_chunk['metadata'][key] = str(value)
            else:
                serializable_chunk['metadata'][key] = value
        serializable_chunks.append(serializable_chunk)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(serializable_chunks, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved chunks (JSON) to: {filepath}")
    return serializable_chunks

def save_chunks_as_text(chunks, chunks_dir):
    """Save individual chunks as separate text files."""
    for idx, chunk in enumerate(chunks, start=1):
        chunk_file = chunks_dir / f"chunk_{idx:03d}.md"
        with open(chunk_file, 'w', encoding='utf-8') as f:
            f.write(f"# Chunk {idx}\n\n")
            f.write(f"**Metadata:**\n")
            f.write(f"- Pages: {chunk.get('metadata', {}).get('page', 'N/A')}\n")
            f.write(f"- Source: {chunk.get('metadata', {}).get('file_path', 'N/A')}\n")
            f.write(f"- Has OCR: {chunk.get('has_ocr', False)}\n")
            if chunk.get('has_ocr'):
                f.write(f"- OCR Confidence: {chunk.get('ocr_confidence', 0):.1f}%\n")
            f.write("\n---\n\n")
            f.write(chunk.get('text', ''))
    print(f"✓ Saved {len(chunks)} individual chunk files to: {chunks_dir}")

def extract_pdf_to_markdown(pdf_path, page_chunks=True, write_images=True, 
                           use_ocr=True, image_format="png", dpi=150):
    """
    Extract PDF content as markdown with optional chunking and enhanced OCR.
    
    Args:
        pdf_path: Path to the PDF file
        page_chunks: Whether to create page-based chunks
        write_images: Whether to extract and save images
        use_ocr: Whether to perform OCR on extracted images
        image_format: Format for extracted images
        dpi: DPI for image extraction
    
    Returns:
        tuple: (chunks_data, ocr_results)
    """
    try:
        if not Path(pdf_path).exists():
            print(f"❌ Error: File not found: {pdf_path}")
            return None, None

        print(f"\n{'='*80}")
        print(f"Processing PDF: {Path(pdf_path).name}")
        print(f"{'='*80}\n")

        base_dir, chunks_dir = setup_output_dirs(pdf_path)
        
        images_dir = base_dir / "images"
        ocr_dir = base_dir / "ocr_results"
        
        if write_images:
            images_dir.mkdir(exist_ok=True)
            image_path = str(images_dir)
        else:
            image_path = None

        print("📄 Step 1: Extracting full document as markdown...")
        full_markdown = pymupdf4llm.to_markdown(
            pdf_path,
            page_chunks=False,
            write_images=write_images,
            image_path=image_path,
            image_format=image_format,
            dpi=dpi
        )
        
        ocr_results = {}
        if write_images and use_ocr and OCR_AVAILABLE:
            print("\n🔍 Step 2: Performing enhanced OCR on extracted images...")
            ocr_results = process_images_with_ocr(images_dir, ocr_dir, pdf_path)
            
            if ocr_results:
                print("\n✨ Step 3: Enhancing markdown with OCR text...")
                full_markdown = enhance_markdown_with_ocr(full_markdown, ocr_results, images_dir)
                
                avg_confidence = sum(r['confidence'] for r in ocr_results.values()) / len(ocr_results)
                print(f"   Average OCR confidence: {avg_confidence:.1f}%")
        else:
            if not OCR_AVAILABLE and use_ocr:
                print("\n⚠️  Step 2: Skipping OCR (dependencies not installed)")
            elif not use_ocr:
                print("\n⏭️  Step 2: Skipping OCR (disabled)")
        
        full_md_file = base_dir / f"{Path(pdf_path).stem}_full.md"
        save_markdown(full_markdown, full_md_file)

        chunks_data = None
        if page_chunks:
            print("\n📑 Step 4: Extracting document with page chunks...")
            chunks = pymupdf4llm.to_markdown(
                pdf_path,
                page_chunks=True,
                write_images=write_images,
                image_path=image_path,
                image_format=image_format,
                dpi=dpi
            )
            
            if ocr_results:
                print("✨ Enhancing chunks with OCR text...")
                chunks = enhance_chunks_with_ocr(chunks, ocr_results)
                chunks_with_ocr = sum(1 for c in chunks if c.get('has_ocr', False))
                print(f"✓ Enhanced {chunks_with_ocr} chunks with OCR data")
            
            print(f"\n✓ Created {len(chunks)} page-based chunks")
            
            print("\n📊 Chunk Statistics:")
            print(f"{'='*80}")
            total_chars = sum(len(chunk.get('text', '')) for chunk in chunks)
            avg_chars = total_chars / len(chunks) if chunks else 0
            print(f"Total chunks: {len(chunks)}")
            print(f"Total characters: {total_chars:,}")
            print(f"Average characters per chunk: {avg_chars:,.0f}")
            if ocr_results:
                chunks_with_ocr = sum(1 for c in chunks if c.get('has_ocr', False))
                print(f"Chunks with OCR data: {chunks_with_ocr}")
                avg_ocr_conf = sum(c.get('ocr_confidence', 0) for c in chunks if c.get('has_ocr', False))
                if chunks_with_ocr > 0:
                    print(f"Average OCR confidence: {avg_ocr_conf/chunks_with_ocr:.1f}%")
            
            if chunks:
                print(f"\n📝 First chunk preview:")
                print(f"{'='*80}")
                first_chunk = chunks[0]
                print(f"Metadata: {first_chunk.get('metadata', {})}")
                print(f"Has OCR: {first_chunk.get('has_ocr', False)}")
                if first_chunk.get('has_ocr'):
                    print(f"OCR Confidence: {first_chunk.get('ocr_confidence', 0):.1f}%")
                preview = first_chunk.get('text', '')[:200]
                print(f"Content preview: {preview}...")
                print(f"{'='*80}")
            
            chunks_json_file = base_dir / f"{Path(pdf_path).stem}_chunks.json"
            chunks_data = save_chunks_as_json(chunks, chunks_json_file)
            
            save_chunks_as_text(chunks, chunks_dir)
            
            combined_chunks_md = base_dir / f"{Path(pdf_path).stem}_chunks_combined.md"
            with open(combined_chunks_md, 'w', encoding='utf-8') as f:
                for idx, chunk in enumerate(chunks, start=1):
                    f.write(f"\n\n{'='*80}\n")
                    f.write(f"# CHUNK {idx}\n")
                    f.write(f"{'='*80}\n\n")
                    f.write(f"**Page:** {chunk.get('metadata', {}).get('page', 'N/A')}\n")
                    f.write(f"**Has OCR:** {chunk.get('has_ocr', False)}\n")
                    if chunk.get('has_ocr'):
                        f.write(f"**OCR Confidence:** {chunk.get('ocr_confidence', 0):.1f}%\n")
                    f.write("\n")
                    f.write(chunk.get('text', ''))
                    f.write("\n")
            print(f"✓ Saved combined chunks markdown to: {combined_chunks_md}")

        print(f"\n{'='*80}")
        print("✅ Extraction Complete!")
        print(f"{'='*80}")
        print(f"\nOutput directory: {base_dir}")
        print(f"\nFiles created:")
        print(f"  - Full markdown: {full_md_file.name}")
        if page_chunks:
            print(f"  - Chunks (JSON): {chunks_json_file.name}")
            print(f"  - Chunks (combined): {combined_chunks_md.name}")
            print(f"  - Individual chunks: {len(chunks)} files in chunks/")
        if write_images:
            print(f"  - Images: {len(list(images_dir.glob('*')))} files in images/")
        if ocr_results:
            print(f"  - OCR results: {len(ocr_results)} files in ocr_results/")
        print(f"{'='*80}\n")
        
        return chunks_data, ocr_results

    except Exception as e:
        print(f"❌ Error processing PDF: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

class PDFChatBot:
    """Chat with PDF using Ollama and {model} with enhanced OCR"""
    
    def __init__(self, chunks: List[Dict], model="gemma3:1b", ollama_url="http://localhost:11434"):
        self.chunks = chunks
        self.model = model
        self.ollama_url = ollama_url
        self.chat_history = []
        
        self.chunks_with_ocr = sum(1 for c in chunks if c.get('has_ocr', False))
        
        if not self.test_ollama_connection():
            raise ConnectionError("Cannot connect to Ollama. Make sure Ollama is running.")
    
    def test_ollama_connection(self):
        """Test if Ollama is running and accessible."""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=30)
            return response.status_code == 200
        except:
            return False
    
    def find_relevant_chunks(self, query: str, top_k: int = 3) -> List[Dict]:
        """Enhanced keyword-based chunk retrieval with OCR awareness."""
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        # Keywords that suggest user is asking about tables/charts/images
        visual_keywords = {'table', 'chart', 'graph', 'figure', 'image', 'data', 'number', 'statistics'}
        has_visual_query = bool(query_words & visual_keywords)
        
        scored_chunks = []
        for idx, chunk in enumerate(self.chunks):
            text_lower = chunk['text'].lower()
            chunk_words = set(text_lower.split())
            
            # Calculate overlap score
            overlap = len(query_words & chunk_words)
            phrase_match = query_lower in text_lower
            
            # Enhanced scoring for OCR chunks
            has_ocr = chunk.get('has_ocr', False)
            ocr_confidence = chunk.get('ocr_confidence', 0)
            
            score = overlap + (10 if phrase_match else 0)
            
            # Boost score for OCR chunks when query is about visual content
            if has_ocr:
                score += 5  # Base boost for having OCR
                if has_visual_query:
                    score += 10  # Extra boost if query is about visual content
                # Boost based on OCR confidence
                score += (ocr_confidence / 20)  # Up to 5 point boost for high confidence
            
            if score > 0:
                scored_chunks.append((score, idx, chunk))
        
        scored_chunks.sort(reverse=True, key=lambda x: x[0])
        return [chunk for _, _, chunk in scored_chunks[:top_k]]
    
    def create_context(self, relevant_chunks: List[Dict]) -> str:
        """Create context from relevant chunks with OCR information."""
        context_parts = []
        for i, chunk in enumerate(relevant_chunks, 1):
            page = chunk['metadata'].get('page', 'Unknown')
            has_ocr = chunk.get('has_ocr', False)
            ocr_conf = chunk.get('ocr_confidence', 0)
            text = chunk['text']
            
            context_header = f"[Chunk {i} - Page {page}"
            if has_ocr:
                context_header += f" - Contains image/chart data (OCR confidence: {ocr_conf:.0f}%)"
            context_header += "]\n"
            
            context_parts.append(f"{context_header}{text}")
        
        return "\n\n".join(context_parts)
    
    def chat(self, user_message: str, use_context: bool = True) -> str:
        """Send a message and get response from Ollama."""
        
        relevant_chunks = []
        context = ""
        if use_context and self.chunks:
            relevant_chunks = self.find_relevant_chunks(user_message)
            if relevant_chunks:
                context = self.create_context(relevant_chunks)
        
        if context:
            system_prompt = """You are a helpful assistant that answers questions based on the provided PDF document context. 
Use the context below to answer the user's question. The context includes:
1. Text extracted from the PDF pages
2. OCR text from images, charts, tables, and figures with layout preservation
3. Confidence scores for OCR data

When answering:
- Always cite the page number when referencing information
- When referencing data from images/charts/tables, mention that it comes from OCR extraction
- If OCR confidence is low (<70%), mention that the data might need verification
- Preserve the structure and layout of tables when discussing them
- If the answer is not in the context, say so clearly

CONTEXT:
""" + context
        else:
            system_prompt = "You are a helpful assistant answering questions about a PDF document."
        
        messages = [{"role": "system", "content": system_prompt}]
        
        for msg in self.chat_history[-10:]:
            messages.append(msg)
        
        messages.append({"role": "user", "content": user_message})
        
        try:
            response = requests.post(
                f"{self.ollama_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False
                },
                timeout=120
            )
            
            if response.status_code == 200:
                result = response.json()
                assistant_message = result['message']['content']
                
                self.chat_history.append({"role": "user", "content": user_message})
                self.chat_history.append({"role": "assistant", "content": assistant_message})
                
                return assistant_message
            else:
                return f"Error: Ollama returned status code {response.status_code}"
        
        except requests.exceptions.Timeout:
            return "Error: Request timed out. The model might be taking too long to respond."
        except Exception as e:
            return f"Error communicating with Ollama: {str(e)}"
    
    def show_relevant_chunks(self, query: str, top_k: int = 3):
        """Display relevant chunks for a query."""
        relevant_chunks = self.find_relevant_chunks(query, top_k)
        
        print(f"\n📚 Found {len(relevant_chunks)} relevant chunks:")
        print("="*80)
        for i, chunk in enumerate(relevant_chunks, 1):
            page = chunk['metadata'].get('page', 'Unknown')
            has_ocr = chunk.get('has_ocr', False)
            ocr_conf = chunk.get('ocr_confidence', 0)
            text_preview = chunk['text'][:300] + "..." if len(chunk['text']) > 300 else chunk['text']
            
            header = f"\nChunk {i} (Page {page})"
            if has_ocr:
                header += f" [OCR Data - Confidence: {ocr_conf:.0f}%]"
            print(header + ":")
            print(f"{text_preview}")
            print("-"*80)

def interactive_chat(chunks: List[Dict], model: str = "gemma3:1b"):
    """Start an interactive chat session with the PDF."""
    
    print(f"\n{'='*80}")
    print("🤖 PDF Chat Bot with Enhanced OCR (",model,")")
    print(f"{'='*80}\n")
    print("Initializing chat bot...")
    
    try:
        chatbot = PDFChatBot(chunks, model=model)
        print("✅ Chat bot ready!\n")
        print(f"📊 Loaded {len(chunks)} chunks ({chatbot.chunks_with_ocr} with OCR data)")
        
        if chatbot.chunks_with_ocr > 0:
            avg_conf = sum(c.get('ocr_confidence', 0) for c in chunks if c.get('has_ocr')) / chatbot.chunks_with_ocr
            print(f"   Average OCR confidence: {avg_conf:.1f}%")
        
        print("\nCommands:")
        print("  - Type your question to chat")
        print("  - 'chunks <query>' - Show relevant chunks for a query")
        print("  - 'history' - Show chat history")
        print("  - 'clear' - Clear chat history")
        print("  - 'stats' - Show chunk statistics")
        print("  - 'exit' or 'quit' - Exit chat")
        print(f"\n{'='*80}\n")
        
        while True:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            elif user_input.lower() == 'clear':
                chatbot.chat_history = []
                print("✓ Chat history cleared.\n")
                continue
            
            elif user_input.lower() == 'stats':
                print(f"\n📊 Statistics:")
                print(f"  Total chunks: {len(chunks)}")
                print(f"  Chunks with OCR: {chatbot.chunks_with_ocr}")
                if chatbot.chunks_with_ocr > 0:
                    avg_conf = sum(c.get('ocr_confidence', 0) for c in chunks if c.get('has_ocr')) / chatbot.chunks_with_ocr
                    print(f"  Average OCR confidence: {avg_conf:.1f}%")
                print(f"  Chat history: {len(chatbot.chat_history)} messages\n")
                continue
            
            elif user_input.lower() == 'history':
                print("\n📜 Chat History:")
                print("="*80)
                for msg in chatbot.chat_history:
                    role = msg['role'].capitalize()
                    content = msg['content'][:100] + "..." if len(msg['content']) > 100 else msg['content']
                    print(f"{role}: {content}\n")
                print("="*80 + "\n")
                continue
            
            elif user_input.lower().startswith('chunks '):
                query = user_input[7:].strip()
                chatbot.show_relevant_chunks(query)
                print()
                continue
            
            print("\n🤔 Thinking...\n")
            response = chatbot.chat(user_input)
            print(f"Assistant: {response}\n")
            print("-"*80 + "\n")
    
    except ConnectionError as e:
        print(f"\n❌ {e}")
        print("Please make sure Ollama is installed and running.")
        print("Install: https://ollama.com/download")
        print(f"Run: ollama run {model}")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(
        description='Extract PDF content with enhanced OCR and chat using Ollama',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract with enhanced OCR and chat
  python script.py document.pdf --chat
  
  # Extract without OCR
  python script.py document.pdf --no-ocr
  
  # Just extract (no chat)
  python script.py document.pdf
  
  # Use different Ollama model
  python script.py document.pdf --chat --model gemma3:1b
  
  # High DPI for better OCR accuracy
  python script.py document.pdf --dpi 300

Enhanced OCR Features:
  - Image preprocessing (denoising, contrast enhancement)
  - Layout-aware text extraction
  - Table detection and formatting
  - Confidence scoring
  - Better handling of multi-column layouts
        """
    )
    
    parser.add_argument('pdf_file', help='Path to the PDF file to process')
    parser.add_argument('--chat', action='store_true',
                       help='Start interactive chat after extraction')
    parser.add_argument('--model', default='gemma3:1b',
                       help='Ollama model to use (default: gemma3:1b)')
    parser.add_argument('--no-chunks', action='store_true', 
                       help='Disable page-based chunking')
    parser.add_argument('--no-images', action='store_true',
                       help='Do not extract images from PDF')
    parser.add_argument('--no-ocr', action='store_true',
                       help='Disable OCR on extracted images')
    parser.add_argument('--image-format', default='png',
                       choices=['png', 'jpg', 'jpeg'],
                       help='Format for extracted images (default: png)')
    parser.add_argument('--dpi', type=int, default=150,
                       help='DPI for image extraction (default: 150, recommend 300 for better OCR)')
    
    args = parser.parse_args()
    
    chunks, ocr_results = extract_pdf_to_markdown(
        args.pdf_file,
        page_chunks=not args.no_chunks,
        write_images=not args.no_images,
        use_ocr=not args.no_ocr,
        image_format=args.image_format,
        dpi=args.dpi
    )
    
    if args.chat:
        if chunks:
            interactive_chat(chunks, model=args.model)
        else:
            print("\n❌ Cannot start chat: No chunks were created.")
            print("Make sure --no-chunks is not used when starting chat.")

if __name__ == "__main__":
    main()