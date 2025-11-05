# import fitz
import pymupdf
from pathlib import Path
import argparse
import os
import pytesseract
from PIL import Image
import io

def extract_and_save_images(page, output_dir, page_num):
    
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
    
    mat = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    pix.save(output_path)

def split_pdf(doc, output_dir: Path, filename_stem: str) -> list:
    """Split PDF into individual pages and save them.
    
    Args:
        doc: PyMuPDF document object
        output_dir: Directory to save split PDFs
        filename_stem: Base name for output files
        
    Returns:
        list: List of paths to created PDF files
    """
    split_files = []
    for page_num in range(len(doc)):
        # Create a new PDF document with just this page
        new_doc = pymupdf.open()  # Create new PDF
        new_doc.insert_pdf(doc, from_page=page_num, to_page=page_num)  # Copy the page
        
        # Save the single-page PDF
        output_path = output_dir / f"{filename_stem}-Page{page_num + 1}.pdf"
        new_doc.save(str(output_path))
        new_doc.close()
        
        split_files.append(output_path)
        print(f"Created: {output_path}")
    
    return split_files

def setup_output_dirs(pdf_path):
    pdf_file = Path(pdf_path)
    base_dir = pdf_file.parent / f"Xtract-{pdf_file.stem}"
    base_dir.mkdir(exist_ok=True)
    
    # Create all required directories
    dirs = {
        'images': base_dir / "saveimages",
        'ocr': base_dir / "useocr",
        'renders': base_dir / "renderpages",
        'split': base_dir / "splitpdf"  # New directory for split PDFs
    }
    
    # Create all directories
    for dir_path in dirs.values():
        dir_path.mkdir(exist_ok=True)
    
    return base_dir, dirs['images'], dirs['ocr'], dirs['renders'], dirs['split']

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

        # Setup directories including the new splitpdf directory
        base_dir, images_dir, ocr_dir, renders_dir, split_dir = setup_output_dirs(pdf_path)
        print(f"\nCreated output directory structure at: {base_dir}")
        
        # Get the filename stem for split PDFs
        pdf_file = Path(pdf_path)
        filename_stem = pdf_file.stem

       
        doc = pymupdf.open(pdf_path)
        
        
        # Save document metadata
        metadata = doc.metadata
        print("\nDocument Metadata:")
        print("="*80)
        print(f"Title: {metadata.get('title', 'N/A')}")
        print(f"Author: {metadata.get('author', 'N/A')}")
        print(f"Subject: {metadata.get('subject', 'N/A')}")
        print(f"Keywords: {metadata.get('keywords', 'N/A')}")
        print(f"Total Pages: {len(doc)}")
        print("="*80)
        
        # Split PDF into individual pages
        print("\nSplitting PDF into individual pages...")
        split_files = split_pdf(doc, split_dir, filename_stem)
        print(f"Created {len(split_files)} individual PDF files in {split_dir}")
        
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
    parser = argparse.ArgumentParser(description='Extract text and other content from a PDF file')
    parser.add_argument('pdf_file', help='Path to the PDF file to process')
    args = parser.parse_args()
    
    # Process the PDF with all features enabled
    extract_pdf_text(args.pdf_file)