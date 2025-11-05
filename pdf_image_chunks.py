import pymupdf4llm
from pathlib import Path
import argparse
import json
import requests
from base64 import b64encode
from typing import Dict, List, Any
import os

def setup_output_dirs(pdf_path: str) -> Dict[str, Path]:
    """Create output directories for different types of content.
    
    Args:
        pdf_path: Path to the PDF file
    Returns:
        Dictionary containing paths for different outputs
    """
    pdf_file = Path(pdf_path)
    base_dir = pdf_file.parent / f"LLM-Xtract-{pdf_file.stem}"
    base_dir.mkdir(exist_ok=True)
    
    # Create directories for different content types
    dirs = {
        'chunks': base_dir / 'text_chunks',
        'images': base_dir / 'extracted_images',
        'combined': base_dir / 'combined_chunks',
        'markdown': base_dir / 'markdown_output'
    }
    
    # Create all directories
    for dir_path in dirs.values():
        dir_path.mkdir(exist_ok=True)
    
    return dirs

def save_json_output(data: Any, filepath: Path) -> None:
    """Save data as JSON file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def save_markdown_output(content: str, filepath: Path) -> None:
    """Save content as markdown file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)

def process_pdf_with_images(pdf_path: str) -> List[Dict]:
    """Process PDF and create chunks with text and images.
    
    Args:
        pdf_path: Path to the PDF file
    Returns:
        List of processed chunks with text and image information
    """
    try:
        if not Path(pdf_path).exists():
            print(f"Error: File not found: {pdf_path}")
            return

        # Setup output directories
        dirs = setup_output_dirs(pdf_path)
        print(f"\nCreated output directory structure at: {dirs['chunks'].parent}")

        # Extract content with images using pymupdf4llm
        print("\nExtracting content with images...")
        
        # Get markdown content with images
        markdown_content = pymupdf4llm.to_markdown(
            pdf_path,
            page_chunks=True,  # Create per-page chunks
            write_images=True,  # Extract and save images
            image_path=str(dirs['images']),  # Save images here
            image_format="png",  # Use PNG format for better quality
        )

        # Process each chunk and combine with images
        processed_chunks = []
        for i, chunk in enumerate(markdown_content, 1):
            # Create a structured chunk with text and image references
            processed_chunk = {
                "chunk_id": i,
                "page_number": chunk.get("page_number", i),
                "text_content": chunk.get("text", ""),
                "images": [],
                "tables": chunk.get("tables", []),
                "coordinates": chunk.get("coordinates", {})
            }

            # Add image information if present
            if "images" in chunk:
                for img_info in chunk["images"]:
                    # Get image name from the path if available, else use a default name
                    img_name = img_info.get("name", "") or img_info.get("path", "")
                    if not img_name:
                        continue
                        
                    img_path = dirs['images'] / img_name
                    if img_path.exists():
                        processed_chunk["images"].append({
                            "path": str(img_path),
                            "coordinates": img_info.get("coordinates", {}),
                            "caption": img_info.get("caption", ""),
                            "size": img_info.get("size", {})
                        })

            processed_chunks.append(processed_chunk)
            
            # Save individual chunk as markdown with image references
            chunk_md = f"# Chunk {i} (Page {processed_chunk['page_number']})\n\n"
            chunk_md += processed_chunk['text_content'] + "\n\n"
            
            # Add image references in markdown
            for img in processed_chunk['images']:
                img_filename = Path(img['path']).name
                chunk_md += f"![Image]({img['path']})\n"
                chunk_md += f"Image coordinates: {img['coordinates']}\n\n"

            # Save individual markdown file
            md_file = dirs['markdown'] / f"chunk_{i}.md"
            save_markdown_output(chunk_md, md_file)

        # Save the complete structured output
        output_info = {
            "document_name": Path(pdf_path).name,
            "total_chunks": len(processed_chunks),
            "chunks": processed_chunks,
            "directory_structure": {k: str(v) for k, v in dirs.items()}
        }
        
        save_json_output(output_info, dirs['combined'] / "complete_extraction.json")
        
        print(f"\nProcessing completed successfully!")
        print(f"Total chunks created: {len(processed_chunks)}")
        print(f"Output directories:")
        for name, path in dirs.items():
            print(f"- {name}: {path}")
            
        return processed_chunks

    except Exception as e:
        print(f"Error processing PDF: {str(e)}")
        raise

def interactive_chat(chunks: List[Dict], model: str = "gemma3:1b"):
    """Start an interactive chat session with the PDF."""
    
    print(f"\n{'='*80}")
    print("🤖 PDF Chat Bot with Ollama (Llama 3.1 8B) + OCR")
    print(f"{'='*80}\n")
    print("Initializing chat bot...")
    
    try:
        chatbot = PDFChatBot(chunks, model=model)
        print("✅ Chat bot ready!\n")
        print(f"📊 Loaded {len(chunks)} chunks")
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

class PDFChatBot:
    """Chat with PDF using Ollama"""
    
    def __init__(self, chunks: List[Dict], model="gemma3:1b", ollama_url="http://localhost:11434"):
        self.chunks = chunks
        self.model = model
        self.ollama_url = ollama_url
        self.chat_history = []
        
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
            # Get text from either text_content or text key
            text = chunk.get('text_content', '') or chunk.get('text', '')
            text_lower = text.lower()
            chunk_words = set(text_lower.split())
            
            # Calculate overlap score
            overlap = len(query_words & chunk_words)
            # Check if query appears as phrase
            phrase_match = query_lower in text_lower
            
            score = overlap + (10 if phrase_match else 0)
            
            if score > 0:
                scored_chunks.append((score, idx, chunk))
        
        # Sort by score and return top_k
        scored_chunks.sort(reverse=True, key=lambda x: x[0])
        return [chunk for _, _, chunk in scored_chunks[:top_k]]
    
    def create_context(self, relevant_chunks: List[Dict]) -> str:
        """Create context from relevant chunks."""
        context_parts = []
        for i, chunk in enumerate(relevant_chunks, 1):
            # Get text from either text_content or text key
            text = chunk.get('text_content', '') or chunk.get('text', '')
            page = chunk.get('page_number', i)
            
            context_header = f"[Chunk {i} - Page {page}]\n"
            context_parts.append(f"{context_header}{text}")
            
            # Add image information if available
            if chunk.get('images'):
                image_info = "\n\nImages in this chunk:\n"
                for img in chunk['images']:
                    caption = img.get('caption', 'No caption available')
                    image_info += f"- Image: {caption}\n"
                context_parts.append(image_info)
        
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
Use the context below to answer the user's question. If the answer is not in the context, say so clearly.
When answering about charts, tables, or images, be sure to describe what you see.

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
            # Get text from either text_content or text key
            text = chunk.get('text_content', '') or chunk.get('text', '')
            page = chunk.get('page_number', i)
            text_preview = text[:300] + "..." if len(text) > 300 else text
            
            print(f"\nChunk {i} (Page {page}):")
            print(f"{text_preview}")
            
            # Show image information if available
            if chunk.get('images'):
                print("\nImages in this chunk:")
                for img in chunk['images']:
                    caption = img.get('caption', 'No caption available')
                    print(f"- {caption}")
                    
            print("-"*80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Extract PDF content with text and images for LLM processing'
    )
    parser.add_argument('pdf_file', help='Path to the PDF file to process')
    parser.add_argument('--chat', action='store_true',
                       help='Start interactive chat after extraction')
    parser.add_argument('--model', default='gemma3:1b',
                       help='Ollama model to use (default: gemma3:1b)')
    args = parser.parse_args()
    
    try:
        processed_chunks = process_pdf_with_images(args.pdf_file)
        
        if args.chat and processed_chunks:
            interactive_chat(processed_chunks, model=args.model)
            
    except Exception as e:
        print(f"\nError during processing: {str(e)}")
        exit(1)