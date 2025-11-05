import pymupdf4llm
from pathlib import Path
import argparse
import json
import os

def setup_output_dirs(pdf_path):
    """Create output directory structure for extracted content."""
    pdf_file = Path(pdf_path)
    base_dir = pdf_file.parent / f"pychunks-{pdf_file.stem}"
    base_dir.mkdir(exist_ok=True)
    
    chunks_dir = base_dir / "chunks"
    chunks_dir.mkdir(exist_ok=True)
    
    return base_dir, chunks_dir

def save_markdown(content, filepath):
    """Save markdown content to a file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✓ Saved markdown to: {filepath}")

def save_chunks_as_json(chunks, filepath):
    """Save chunks as JSON for easy parsing."""
    # Convert chunks to JSON-serializable format
    serializable_chunks = []
    for chunk in chunks:
        serializable_chunk = {
            'text': chunk.get('text', ''),
            'metadata': {}
        }
        # Convert metadata to serializable format
        metadata = chunk.get('metadata', {})
        for key, value in metadata.items():
            # Convert non-serializable objects to strings
            if hasattr(value, '__dict__'):
                serializable_chunk['metadata'][key] = str(value)
            else:
                serializable_chunk['metadata'][key] = value
        serializable_chunks.append(serializable_chunk)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(serializable_chunks, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved chunks (JSON) to: {filepath}")

def save_chunks_as_text(chunks, chunks_dir):
    """Save individual chunks as separate text files."""
    for idx, chunk in enumerate(chunks, start=1):
        chunk_file = chunks_dir / f"chunk_{idx:03d}.md"
        with open(chunk_file, 'w', encoding='utf-8') as f:
            # Write metadata
            f.write(f"# Chunk {idx}\n\n")
            f.write(f"**Metadata:**\n")
            f.write(f"- Pages: {chunk.get('metadata', {}).get('page', 'N/A')}\n")
            f.write(f"- Source: {chunk.get('metadata', {}).get('file_path', 'N/A')}\n\n")
            f.write("---\n\n")
            # Write content
            f.write(chunk.get('text', ''))
    print(f"✓ Saved {len(chunks)} individual chunk files to: {chunks_dir}")

def extract_pdf_to_markdown(pdf_path, page_chunks=True, write_images=True, 
                           image_format="png", dpi=150):
    """
    Extract PDF content as markdown with optional chunking.
    
    Args:
        pdf_path: Path to the PDF file
        page_chunks: Whether to create page-based chunks
        write_images: Whether to extract and save images
        image_format: Format for extracted images (png, jpg, etc.)
        dpi: DPI for image extraction
    """
    try:
        if not Path(pdf_path).exists():
            print(f"❌ Error: File not found: {pdf_path}")
            return

        print(f"\n{'='*80}")
        print(f"Processing PDF: {Path(pdf_path).name}")
        print(f"{'='*80}\n")

        # Setup output directories
        base_dir, chunks_dir = setup_output_dirs(pdf_path)
        
        # Create images directory if needed
        if write_images:
            images_dir = base_dir / "images"
            images_dir.mkdir(exist_ok=True)
            image_path = str(images_dir)
        else:
            image_path = None

        # Extract as complete markdown document
        print("📄 Extracting full document as markdown...")
        full_markdown = pymupdf4llm.to_markdown(
            pdf_path,
            page_chunks=False,
            write_images=write_images,
            image_path=image_path,
            image_format=image_format,
            dpi=dpi
        )
        
        # Save full markdown
        full_md_file = base_dir / f"{Path(pdf_path).stem}_full.md"
        save_markdown(full_markdown, full_md_file)

        # Extract as page chunks
        if page_chunks:
            print("\n📑 Extracting document with page chunks...")
            chunks = pymupdf4llm.to_markdown(
                pdf_path,
                page_chunks=True,
                write_images=write_images,
                image_path=image_path,
                image_format=image_format,
                dpi=dpi
            )
            
            print(f"\n✓ Created {len(chunks)} page-based chunks")
            
            # Display chunk statistics
            print("\n📊 Chunk Statistics:")
            print(f"{'='*80}")
            total_chars = sum(len(chunk.get('text', '')) for chunk in chunks)
            avg_chars = total_chars / len(chunks) if chunks else 0
            print(f"Total chunks: {len(chunks)}")
            print(f"Total characters: {total_chars:,}")
            print(f"Average characters per chunk: {avg_chars:,.0f}")
            
            # Show sample chunk info
            if chunks:
                print(f"\n📝 First chunk preview:")
                print(f"{'='*80}")
                first_chunk = chunks[0]
                print(f"Metadata: {first_chunk.get('metadata', {})}")
                preview = first_chunk.get('text', '')[:200]
                print(f"Content preview: {preview}...")
                print(f"{'='*80}")
            
            # Save chunks in different formats
            chunks_json_file = base_dir / f"{Path(pdf_path).stem}_chunks.json"
            save_chunks_as_json(chunks, chunks_json_file)
            
            save_chunks_as_text(chunks, chunks_dir)
            
            # Create a combined chunks markdown file
            combined_chunks_md = base_dir / f"{Path(pdf_path).stem}_chunks_combined.md"
            with open(combined_chunks_md, 'w', encoding='utf-8') as f:
                for idx, chunk in enumerate(chunks, start=1):
                    f.write(f"\n\n{'='*80}\n")
                    f.write(f"# CHUNK {idx}\n")
                    f.write(f"{'='*80}\n\n")
                    f.write(f"**Page:** {chunk.get('metadata', {}).get('page', 'N/A')}\n\n")
                    f.write(chunk.get('text', ''))
                    f.write("\n")
            print(f"✓ Saved combined chunks markdown to: {combined_chunks_md}")

        # Summary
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
            print(f"  - Images: Saved to images/")
        print(f"{'='*80}\n")

    except Exception as e:
        print(f"❌ Error processing PDF: {str(e)}")
        import traceback
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(
        description='Extract PDF content as markdown and chunks using pymupdf4llm',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic extraction with chunks
  python script.py document.pdf
  
  # Extract without creating chunks
  python script.py document.pdf --no-chunks
  
  # Extract without images
  python script.py document.pdf --no-images
  
  # High-quality image extraction
  python script.py document.pdf --dpi 300 --image-format jpg
        """
    )
    
    parser.add_argument('pdf_file', help='Path to the PDF file to process')
    parser.add_argument('--no-chunks', action='store_true', 
                       help='Disable page-based chunking')
    parser.add_argument('--no-images', action='store_true',
                       help='Do not extract images from PDF')
    parser.add_argument('--image-format', default='png',
                       choices=['png', 'jpg', 'jpeg'],
                       help='Format for extracted images (default: png)')
    parser.add_argument('--dpi', type=int, default=150,
                       help='DPI for image extraction (default: 150)')
    
    args = parser.parse_args()
    
    # Process the PDF
    extract_pdf_to_markdown(
        args.pdf_file,
        page_chunks=not args.no_chunks,
        write_images=not args.no_images,
        image_format=args.image_format,
        dpi=args.dpi
    )

if __name__ == "__main__":
    main()