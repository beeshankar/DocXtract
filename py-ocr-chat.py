import pymupdf4llm
from pathlib import Path
import argparse
import json
import os
import requests
from typing import List, Dict, Tuple
import re

# OCR imports with graceful degradation
try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("⚠️  Warning: pytesseract or PIL not available. OCR will be disabled.")
    print("   Install with: pip install pytesseract pillow")

def setup_output_dirs(pdf_path):
    """Create output directory structure for extracted content."""
    pdf_file = Path(pdf_path)
    base_dir = pdf_file.parent / f"py-ocr-rag-{pdf_file.stem}"
    base_dir.mkdir(exist_ok=True)
    
    chunks_dir = base_dir / "chunks"
    chunks_dir.mkdir(exist_ok=True)
    
    return base_dir, chunks_dir

def perform_ocr_on_image(image_path: str) -> str:
    """
    Perform OCR on an image file.
    
    Args:
        image_path: Path to the image file
    
    Returns:
        str: Extracted text from image
    """
    if not OCR_AVAILABLE:
        return "[OCR not available - install pytesseract and pillow]"
    
    try:
        image = Image.open(image_path)
        text = pytesseract.image_to_string(image, lang='eng')
        return text.strip()
    except Exception as e:
        return f"[OCR Error: {str(e)}]"

def process_images_with_ocr(images_dir: Path, ocr_dir: Path) -> Dict[str, str]:
    """
    Process all images in the images directory with OCR.
    
    Args:
        images_dir: Directory containing extracted images
        ocr_dir: Directory to save OCR results
    
    Returns:
        dict: Mapping of image filename to OCR text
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
    
    print(f"\n🔍 Processing {len(image_files)} images with OCR...")
    
    for img_file in image_files:
        print(f"   Processing: {img_file.name}...", end=' ')
        
        # Perform OCR
        ocr_text = perform_ocr_on_image(str(img_file))
        
        # Save OCR result
        ocr_filename = img_file.stem + '_ocr.txt'
        ocr_filepath = ocr_dir / ocr_filename
        
        with open(ocr_filepath, 'w', encoding='utf-8') as f:
            f.write(f"OCR Text from: {img_file.name}\n")
            f.write("="*80 + "\n\n")
            f.write(ocr_text)
        
        ocr_results[img_file.name] = ocr_text
        print(f"✓ ({len(ocr_text)} chars)")
    
    print(f"✅ OCR complete! Saved to: {ocr_dir}")
    return ocr_results

def enhance_markdown_with_ocr(markdown_text: str, ocr_results: Dict[str, str], 
                               images_dir: Path) -> str:
    """
    Enhance markdown by adding OCR text near image references.
    
    Args:
        markdown_text: Original markdown text
        ocr_results: Dictionary mapping image filenames to OCR text
        images_dir: Path to images directory
    
    Returns:
        str: Enhanced markdown with OCR text
    """
    if not ocr_results:
        return markdown_text
    
    # Find all image references in markdown
    # Pattern: ![...](path/to/image.png)
    image_pattern = r'!\[([^\]]*)\]\(([^)]+)\)'
    
    def replace_image(match):
        alt_text = match.group(1)
        image_path = match.group(2)
        
        # Extract filename from path
        image_filename = Path(image_path).name
        
        # Check if we have OCR for this image
        if image_filename in ocr_results:
            ocr_text = ocr_results[image_filename]
            
            # Only add OCR if there's meaningful text
            if ocr_text and len(ocr_text.strip()) > 10:
                # Create enhanced markdown with OCR text
                enhanced = f"{match.group(0)}\n\n"
                enhanced += f"**📊 Image Content (OCR):**\n"
                enhanced += f"```\n{ocr_text[:500]}{'...' if len(ocr_text) > 500 else ''}\n```\n"
                return enhanced
        
        return match.group(0)
    
    enhanced_markdown = re.sub(image_pattern, replace_image, markdown_text)
    return enhanced_markdown

def enhance_chunks_with_ocr(chunks: List[Dict], ocr_results: Dict[str, str]) -> List[Dict]:
    """
    Enhance chunks by adding OCR text from images.
    
    Args:
        chunks: List of chunk dictionaries
        ocr_results: Dictionary mapping image filenames to OCR text
    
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
                    ocr_text = ocr_results[image_filename]
                    if ocr_text and len(ocr_text.strip()) > 10:
                        chunk_ocr_texts.append(
                            f"\n[Image: {image_filename}]\n{ocr_text}"
                        )
            
            # Append OCR text to chunk
            if chunk_ocr_texts:
                enhanced_chunk['text'] = text + "\n\n" + "\n".join(chunk_ocr_texts)
                enhanced_chunk['has_ocr'] = True
        
        enhanced_chunks.append(enhanced_chunk)
    
    return enhanced_chunks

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
            'metadata': {},
            'has_ocr': chunk.get('has_ocr', False)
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
    return serializable_chunks

def save_chunks_as_text(chunks, chunks_dir):
    """Save individual chunks as separate text files."""
    for idx, chunk in enumerate(chunks, start=1):
        chunk_file = chunks_dir / f"chunk_{idx:03d}.md"
        with open(chunk_file, 'w', encoding='utf-8') as f:
            # Write metadata
            f.write(f"# Chunk {idx}\n\n")
            f.write(f"**Metadata:**\n")
            f.write(f"- Pages: {chunk.get('metadata', {}).get('page', 'N/A')}\n")
            f.write(f"- Source: {chunk.get('metadata', {}).get('file_path', 'N/A')}\n")
            f.write(f"- Has OCR: {chunk.get('has_ocr', False)}\n\n")
            f.write("---\n\n")
            # Write content
            f.write(chunk.get('text', ''))
    print(f"✓ Saved {len(chunks)} individual chunk files to: {chunks_dir}")

def extract_pdf_to_markdown(pdf_path, page_chunks=True, write_images=True, 
                           use_ocr=True, image_format="png", dpi=150):
    """
    Extract PDF content as markdown with optional chunking and OCR.
    
    Args:
        pdf_path: Path to the PDF file
        page_chunks: Whether to create page-based chunks
        write_images: Whether to extract and save images
        use_ocr: Whether to perform OCR on extracted images
        image_format: Format for extracted images (png, jpg, etc.)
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

        # Setup output directories
        base_dir, chunks_dir = setup_output_dirs(pdf_path)
        
        # Create directories
        images_dir = base_dir / "images"
        ocr_dir = base_dir / "ocr_results"
        
        if write_images:
            images_dir.mkdir(exist_ok=True)
            image_path = str(images_dir)
        else:
            image_path = None

        # Step 1: Extract as complete markdown document
        print("📄 Step 1: Extracting full document as markdown...")
        full_markdown = pymupdf4llm.to_markdown(
            pdf_path,
            page_chunks=False,
            write_images=write_images,
            image_path=image_path,
            image_format=image_format,
            dpi=dpi
        )
        
        # Step 2: Perform OCR on extracted images
        ocr_results = {}
        if write_images and use_ocr and OCR_AVAILABLE:
            print("\n🔍 Step 2: Performing OCR on extracted images...")
            ocr_results = process_images_with_ocr(images_dir, ocr_dir)
            
            # Enhance full markdown with OCR
            if ocr_results:
                print("\n✨ Step 3: Enhancing markdown with OCR text...")
                full_markdown = enhance_markdown_with_ocr(full_markdown, ocr_results, images_dir)
        else:
            if not OCR_AVAILABLE and use_ocr:
                print("\n⚠️  Step 2: Skipping OCR (dependencies not installed)")
            elif not use_ocr:
                print("\n⏭️  Step 2: Skipping OCR (disabled)")
        
        # Save full markdown
        full_md_file = base_dir / f"{Path(pdf_path).stem}_full.md"
        save_markdown(full_markdown, full_md_file)

        chunks_data = None
        # Step 3: Extract as page chunks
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
            
            # Enhance chunks with OCR
            if ocr_results:
                print("✨ Enhancing chunks with OCR text...")
                chunks = enhance_chunks_with_ocr(chunks, ocr_results)
                chunks_with_ocr = sum(1 for c in chunks if c.get('has_ocr', False))
                print(f"✓ Enhanced {chunks_with_ocr} chunks with OCR data")
            
            print(f"\n✓ Created {len(chunks)} page-based chunks")
            
            # Display chunk statistics
            print("\n📊 Chunk Statistics:")
            print(f"{'='*80}")
            total_chars = sum(len(chunk.get('text', '')) for chunk in chunks)
            avg_chars = total_chars / len(chunks) if chunks else 0
            print(f"Total chunks: {len(chunks)}")
            print(f"Total characters: {total_chars:,}")
            print(f"Average characters per chunk: {avg_chars:,.0f}")
            if ocr_results:
                print(f"Chunks with OCR data: {sum(1 for c in chunks if c.get('has_ocr', False))}")
            
            # Show sample chunk info
            if chunks:
                print(f"\n📝 First chunk preview:")
                print(f"{'='*80}")
                first_chunk = chunks[0]
                print(f"Metadata: {first_chunk.get('metadata', {})}")
                print(f"Has OCR: {first_chunk.get('has_ocr', False)}")
                preview = first_chunk.get('text', '')[:200]
                print(f"Content preview: {preview}...")
                print(f"{'='*80}")
            
            # Save chunks in different formats
            chunks_json_file = base_dir / f"{Path(pdf_path).stem}_chunks.json"
            chunks_data = save_chunks_as_json(chunks, chunks_json_file)
            
            save_chunks_as_text(chunks, chunks_dir)
            
            # Create a combined chunks markdown file
            combined_chunks_md = base_dir / f"{Path(pdf_path).stem}_chunks_combined.md"
            with open(combined_chunks_md, 'w', encoding='utf-8') as f:
                for idx, chunk in enumerate(chunks, start=1):
                    f.write(f"\n\n{'='*80}\n")
                    f.write(f"# CHUNK {idx}\n")
                    f.write(f"{'='*80}\n\n")
                    f.write(f"**Page:** {chunk.get('metadata', {}).get('page', 'N/A')}\n")
                    f.write(f"**Has OCR:** {chunk.get('has_ocr', False)}\n\n")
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
    """Chat with PDF using Ollama and Llama 3.1 8B"""
    
    def __init__(self, chunks: List[Dict], model="gemma3:1b", ollama_url="http://localhost:11434"):
        self.chunks = chunks
        self.model = model
        self.ollama_url = ollama_url
        self.chat_history = []
        
        # Count chunks with OCR
        self.chunks_with_ocr = sum(1 for c in chunks if c.get('has_ocr', False))
        
        # Test Ollama connection
        if not self.test_ollama_connection():
            raise ConnectionError("Cannot connect to Ollama. Make sure Ollama is running.")
    
    def test_ollama_connection(self):
        """Test if Ollama is running and accessible."""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def find_relevant_chunks(self, query: str, top_k: int = 3) -> List[Dict]:
        """Simple keyword-based chunk retrieval."""
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        # Score chunks based on keyword overlap
        scored_chunks = []
        for idx, chunk in enumerate(self.chunks):
            text_lower = chunk['text'].lower()
            chunk_words = set(text_lower.split())
            
            # Calculate overlap score
            overlap = len(query_words & chunk_words)
            # Check if query appears as phrase
            phrase_match = query_lower in text_lower
            # Boost score if chunk has OCR data
            ocr_boost = 5 if chunk.get('has_ocr', False) else 0
            
            score = overlap + (10 if phrase_match else 0) + ocr_boost
            
            if score > 0:
                scored_chunks.append((score, idx, chunk))
        
        # Sort by score and return top_k
        scored_chunks.sort(reverse=True, key=lambda x: x[0])
        return [chunk for _, _, chunk in scored_chunks[:top_k]]
    
    def create_context(self, relevant_chunks: List[Dict]) -> str:
        """Create context from relevant chunks."""
        context_parts = []
        for i, chunk in enumerate(relevant_chunks, 1):
            page = chunk['metadata'].get('page', 'Unknown')
            has_ocr = chunk.get('has_ocr', False)
            text = chunk['text']
            
            context_header = f"[Chunk {i} - Page {page}"
            if has_ocr:
                context_header += " - Contains image/chart data"
            context_header += "]\n"
            
            context_parts.append(f"{context_header}{text}")
        
        return "\n\n".join(context_parts)
    
    def chat(self, user_message: str, use_context: bool = True) -> str:
        """Send a message and get response from Ollama."""
        
        # Find relevant chunks
        relevant_chunks = []
        context = ""
        if use_context and self.chunks:
            relevant_chunks = self.find_relevant_chunks(user_message)
            if relevant_chunks:
                context = self.create_context(relevant_chunks)
        
        # Build the prompt
        if context:
            system_prompt = """You are a helpful assistant that answers questions based on the provided PDF document context. 
Use the context below to answer the user's question. The context includes text extracted from the PDF pages and OCR text from images/charts.
If the answer is not in the context, say so clearly.
Always cite the page number when referencing information from the document.
When answering about charts, tables, or images, mention that the data comes from OCR extraction.

CONTEXT:
""" + context
        else:
            system_prompt = "You are a helpful assistant answering questions about a PDF document."
        
        # Prepare messages for Ollama
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        # Add chat history (last 5 exchanges)
        for msg in self.chat_history[-10:]:
            messages.append(msg)
        
        # Add current user message
        messages.append({"role": "user", "content": user_message})
        
        # Call Ollama API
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
                
                # Update chat history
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
            text_preview = chunk['text'][:300] + "..." if len(chunk['text']) > 300 else chunk['text']
            print(f"\nChunk {i} (Page {page}) {'[Has OCR Data]' if has_ocr else ''}:")
            print(f"{text_preview}")
            print("-"*80)

def interactive_chat(chunks: List[Dict], model: str = "gemma3:1b"):
    """Start an interactive chat session with the PDF."""
    
    print(f"\n{'='*80}")
    print("🤖 PDF Chat Bot with Ollama (Llama 3.1 8B) + OCR")
    print(f"{'='*80}\n")
    print("Initializing chat bot...")
    
    try:
        chatbot = PDFChatBot(chunks, model=model)
        print("✅ Chat bot ready!\n")
        print(f"📊 Loaded {len(chunks)} chunks ({chatbot.chunks_with_ocr} with OCR data)")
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
            
            # Regular chat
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
        description='Extract PDF content with OCR and chat using Ollama',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract with OCR and chat
  python script.py document.pdf --chat
  
  # Extract without OCR
  python script.py document.pdf --no-ocr
  
  # Just extract (no chat)
  python script.py document.pdf
  
  # Use different Ollama model
  python script.py document.pdf --chat --model gemma3:1b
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
                       help='DPI for image extraction (default: 150)')
    
    args = parser.parse_args()
    
    # Process the PDF
    chunks, ocr_results = extract_pdf_to_markdown(
        args.pdf_file,
        page_chunks=not args.no_chunks,
        write_images=not args.no_images,
        use_ocr=not args.no_ocr,
        image_format=args.image_format,
        dpi=args.dpi
    )
    
    # Start chat if requested
    if args.chat:
        if chunks:
            interactive_chat(chunks, model=args.model)
        else:
            print("\n❌ Cannot start chat: No chunks were created.")
            print("Make sure --no-chunks is not used when starting chat.")

if __name__ == "__main__":
    main()