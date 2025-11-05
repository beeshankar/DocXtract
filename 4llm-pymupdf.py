import pymupdf4llm
import pymupdf
from pathlib import Path
import argparse
import os
import json
from typing import Dict, List, Any

def setup_output_dirs(pdf_path: str) -> Dict[str, Path]:
    """Create output directories for different pymupdf4llm features.
    
    Args:
        pdf_path: Path to the PDF file
    Returns:
        Dictionary containing paths for different feature outputs
    """
    pdf_file = Path(pdf_path)
    base_dir = pdf_file.parent / f"LLM-Xtract-{pdf_file.stem}"
    base_dir.mkdir(exist_ok=True)
    
    # Create directories for different features
    dirs = {
        'chunks': base_dir / 'text_chunks',
        'tables': base_dir / 'tables',
        'structured': base_dir / 'structured_info',
        'layout': base_dir / 'layout_analysis',
        'visual': base_dir / 'visual_elements',
        'summary': base_dir / 'summary'
    }
    
    # Create all directories
    for dir_path in dirs.values():
        dir_path.mkdir(exist_ok=True)
    
    return dirs

def save_json_output(data: Any, filepath: Path) -> None:
    """Save data as JSON file.
    
    Args:
        data: Data to save
        filepath: Path to save the JSON file
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def save_text_output(text: str, filepath: Path) -> None:
    """Save text content to a file.
    
    Args:
        text: Text content to save
        filepath: Path to save the text file
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(text)

def extract_and_analyze_pdf(pdf_path: str) -> None:
    """Extract and analyze PDF using pymupdf4llm features.
    
    Args:
        pdf_path: Path to the PDF file
    """
    try:
        if not Path(pdf_path).exists():
            print(f"Error: File not found: {pdf_path}")
            return

        # Setup output directories
        dirs = setup_output_dirs(pdf_path)
        print(f"\nCreated output directory structure for LLM analysis")

        # Initialize PDF document
        doc = pymupdf.open(pdf_path)
        
        # 1. Extract Text using TextExtractor
        print("\nExtracting text with structure...")
        extractor = pymupdf4llm.TextExtractor(doc)
        
        # Get hierarchical structure
        hierarchy = extractor.get_hierarchy()
        save_json_output(hierarchy, dirs['structured'] / "document_hierarchy.json")
        print("Saved document hierarchy")
        
        # Extract text with different strategies
        for strategy in ['plain', 'blocks', 'words']:
            text_data = extractor.extract_text(strategy=strategy)
            save_json_output(text_data, dirs['text_chunks'] / f"text_{strategy}.json")
            print(f"Saved {strategy} text extraction")
        
        # 2. Use TextMiner for semantic analysis
        print("\nPerforming semantic analysis...")
        miner = pymupdf4llm.TextMiner(doc)
        
        # Get document sections
        sections = miner.get_sections()
        save_json_output(sections, dirs['structured'] / "document_sections.json")
        print("Saved document sections")
        
        # Get structured data
        structured_data = miner.get_structured_data()
        save_json_output(structured_data, dirs['structured'] / "structured_data.json")
        print("Saved structured data")

        # 3. Layout Analysis with LayoutAnalyzer
        print("\nAnalyzing layout...")
        analyzer = pymupdf4llm.LayoutAnalyzer(doc)
        
        for page_num, page in enumerate(doc, 1):
            # Get layout elements
            layout = analyzer.analyze_page(page)
            layout_file = dirs['layout'] / f"page_{page_num}_layout.json"
            save_json_output(layout, layout_file)
            
            # Get text blocks with positions
            blocks = analyzer.get_text_blocks(page)
            blocks_file = dirs['layout'] / f"page_{page_num}_blocks.json"
            save_json_output(blocks, blocks_file)
            
            print(f"Saved layout analysis for page {page_num}")

        # 4. Table Extraction
        print("\nExtracting tables...")
        for page_num, page in enumerate(doc, 1):
            tables = analyzer.extract_tables(page)
            if tables:
                for table_num, table in enumerate(tables, 1):
                    table_file = dirs['tables'] / f"page_{page_num}_table_{table_num}.json"
                    save_json_output(table, table_file)
                    print(f"Saved table {table_num} from page {page_num}")

        # Save document metadata and summary
        metadata = doc.metadata
        summary = {
            'filename': Path(pdf_path).name,
            'page_count': len(doc),
            'metadata': metadata,
            'sections_count': len(sections),
            'extraction_info': {
                'has_tables': bool(tables),
                'structured_data_found': bool(structured_data),
                'document_type': miner.get_document_type() if hasattr(miner, 'get_document_type') else 'unknown'
            }
        }
        save_json_output(summary, dirs['summary'] / "document_summary.json")
        print("\nSaved document summary")

        doc.close()

    except Exception as e:
        print(f"Error processing PDF: {str(e)}")
        raise
    
    image_list = page.get_images()
    images_saved = []
    
    for img_num, img in enumerate(image_list, start=1):
        try:
            xref = img[0]  
            base_image = page.parent.extract_image(xref)
            
            if base_image:
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                image_filename = f"page{page_num}_img{img_num}.{image_ext}"
                image_path = os.path.join(output_dir, image_filename)
                
                with open(image_path, "wb") as img_file:
                    img_file.write(image_bytes)
                images_saved.append(image_path)
                
        except Exception as e:
            print(f"Error saving image {img_num} from page {page_num}: {str(e)}")
    
    return images_saved

def perform_ocr(page):
    
    
    pix = page.get_pixmap()
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    
   
    return pytesseract.image_to_string(img)

def render_page_as_image(page, output_path, zoom=2):
    
    mat = PyMuPDF.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    pix.save(output_path)

def setup_output_dirs(pdf_path):
    pdf_file = Path(pdf_path)
    base_dir = pdf_file.parent / f"Xtract-{pdf_file.stem}"
    base_dir.mkdir(exist_ok=True)
    
    images_dir = base_dir / "saveimages"
    ocr_dir = base_dir / "useocr"
    renders_dir = base_dir / "renderpages"
    
    images_dir.mkdir(exist_ok=True)
    ocr_dir.mkdir(exist_ok=True)
    renders_dir.mkdir(exist_ok=True)
    
    return base_dir, images_dir, ocr_dir, renders_dir

def save_text_output(text, filepath):
    """Save text content to a file.
    
    Args:
        text: Text content to save
        filepath: Path to the output file
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(text)

def extract_pdf_text(pdf_path):
    try:
        if not Path(pdf_path).exists():
            print(f"Error: File not found: {pdf_path}")
            return

        base_dir, images_dir, ocr_dir, renders_dir = setup_output_dirs(pdf_path)
        print(f"\nCreated output directory structure at: {base_dir}")

       
        doc = PyMuPDF.open(pdf_path)
        
        
        metadata = doc.metadata
        print("\nDocument Metadata:")
        print("="*80)
        print(f"Title: {metadata.get('title', 'N/A')}")
        print(f"Author: {metadata.get('author', 'N/A')}")
        print(f"Subject: {metadata.get('subject', 'N/A')}")
        print(f"Keywords: {metadata.get('keywords', 'N/A')}")
        print(f"Total Pages: {len(doc)}")
        print("="*80)

        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            print(f"\nPage {page_num + 1} Content:")
            print("="*80)
            
            
            # Extract and save normal text
            text = page.get_text()
            page_text_file = base_dir / f"page_{page_num + 1}_text.txt"
            save_text_output(text, page_text_file)
            print(f"Saved text to: {page_text_file}")
            
            # Perform OCR if needed
            if not text.strip():
                print("No text found, attempting OCR...")
                ocr_text = perform_ocr(page)
                ocr_file = ocr_dir / f"page_{page_num + 1}_ocr.txt"
                save_text_output(ocr_text, ocr_file)
                print(f"Saved OCR text to: {ocr_file}")
                text = ocr_text
            
            # Print text content
            print(f"\nPage {page_num + 1} Content:")
            print("="*80)
            print(text)
            
            # Save page information
            print(f"\nPage {page_num + 1} Details:")
            print(f"Dimensions: {page.rect}")
            print(f"Rotation: {page.rotation}")
            
            # Extract and save images
            image_list = page.get_images()
            if image_list:
                print(f"Number of images on page: {len(image_list)}")
                saved_images = extract_and_save_images(page, images_dir, page_num + 1)
                print("Saved images:", saved_images)
            
            # Process links
            links = page.get_links()
            if links:
                print("\nLinks found on page:")
                for link in links:
                    print(f"- {link}")
                links_file = base_dir / f"page_{page_num + 1}_links.txt"
                save_text_output("\n".join(str(link) for link in links), links_file)
            
            # Render page as image
            render_path = renders_dir / f"page_{page_num + 1}.png"
            render_page_as_image(page, str(render_path))
            print(f"\nPage rendered as image: {render_path}")
            
            print("="*80)

        
        toc = doc.get_toc()
        if toc:
            print("\nTable of Contents:")
            print("="*80)
            for t in toc:
                print(f"{'  ' * (t[0]-1)}{t[1]} (Page {t[2]})")
            print("="*80)

        
        doc.close()

    except Exception as e:
        print(f"Error processing PDF: {str(e)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Extract and analyze PDF using pymupdf4llm features'
    )
    parser.add_argument('pdf_file', help='Path to the PDF file to process')
    args = parser.parse_args()
    
    try:
        extract_and_analyze_pdf(args.pdf_file)
        print("\nAnalysis completed successfully!")
    except Exception as e:
        print(f"\nError during analysis: {str(e)}")
        exit(1)