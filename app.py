from flask import Flask, request, render_template, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import os
from pathlib import Path
import json
import sys
import requests
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

# Import the module (both filenames supported)
try:
    from py_ocr_improved import extract_pdf_to_markdown, interactive_chat, PDFChatBot
except ImportError:
    from py_ocr_improved import extract_pdf_to_markdown, interactive_chat, PDFChatBot

app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['OUTPUT_FOLDER'] = 'output'

# Ensure upload and output directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Global variables to store processing results
current_chunks = None
current_ocr_results = None
current_pdf_path = None
current_output_dir = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'pdf_file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['pdf_file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and file.filename.endswith('.pdf'):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Get processing options from form
        options = {
            'page_chunks': 'no_chunks' not in request.form,
            'write_images': 'no_images' not in request.form,
            'use_ocr': 'no_ocr' not in request.form,
            'image_format': request.form.get('image_format', 'png'),
            'dpi': int(request.form.get('dpi', 150))
        }
        
        # Process the PDF
        global current_chunks, current_ocr_results, current_pdf_path, current_output_dir
        try:
            current_chunks, current_ocr_results = extract_pdf_to_markdown(
                filepath,
                page_chunks=options['page_chunks'],
                write_images=options['write_images'],
                use_ocr=options['use_ocr'],
                image_format=options['image_format'],
                dpi=options['dpi']
            )
            
            current_pdf_path = filepath
            # Get the output directory path from the base filename
            current_output_dir = str(Path(filepath).parent / f"ocr-improved-{Path(filepath).stem}")
            
            # Prepare processing results summary
            results = {
                'success': True,
                'filename': filename,
                'chunks_count': len(current_chunks) if current_chunks else 0,
                'ocr_results_count': len(current_ocr_results) if current_ocr_results else 0,
                'output_dir': current_output_dir
            }
            
            # Add links to generated files
            if current_output_dir:
                output_path = Path(current_output_dir)
                results['files'] = {
                    'full_markdown': str(next(output_path.glob('*_full.md'), None)),
                    'chunks_json': str(next(output_path.glob('*_chunks.json'), None)),
                    'chunks_combined': str(next(output_path.glob('*_chunks_combined.md'), None))
                }
            
            return jsonify(results)
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/chat', methods=['POST'])
def chat():
    if not current_output_dir:
        return jsonify({'error': 'No PDF has been processed yet'}), 400
    
    try:
        data = request.get_json(force=True)  # This handles both application/json and text/plain
    except Exception as e:
        return jsonify({'error': 'Invalid JSON data'}), 400
        
    if not data:
        return jsonify({'error': 'No data provided'}), 400
        
    message = data.get('message')
    model = data.get('model', 'gemma3:1b')
    context_files = data.get('context_files', [])
    
    if not message:
        return jsonify({'error': 'No message provided'}), 400
    
    try:
        # Start with the full markdown content by default
        output_path = Path(current_output_dir)
        full_md_file = next(output_path.glob('*_full.md'), None)
        
        if not full_md_file:
            return jsonify({'error': 'Could not find processed content'}), 500
            
        with open(full_md_file, 'r', encoding='utf-8') as f:
            base_content = f.read()
            
        # Convert the content into a format PDFChatBot expects
        content_chunk = {
            'text': base_content,
            'metadata': {'page': 1},  # Default metadata
        }
        content_chunks = [content_chunk]  # Use full markdown as primary context
        
        # Add content from additionally selected files
        for filename in context_files:
            if filename != full_md_file.name:  # Skip if it's the same as full markdown
                file_path = Path(current_output_dir) / filename
                if file_path.exists():
                    with open(file_path, 'r', encoding='utf-8') as f:
                        additional_content = f.read()
                        chunk = {
                            'text': additional_content,
                            'metadata': {'page': 1},  # Default metadata
                        }
                        content_chunks.append(chunk)
        
        chatbot = PDFChatBot(content_chunks, model=model)
        response = chatbot.chat(message)
        return jsonify({
            'response': response,
            'chunks_used': len(chatbot.find_relevant_chunks(message))
        })
    except ConnectionRefusedError:
        return jsonify({
            'error': 'Cannot connect to Ollama. Please make sure Ollama is running on your system. You can start it by running "ollama serve" in a terminal.'
        }), 503
    except Exception as e:
        if "connection refused" in str(e).lower():
            return jsonify({
                'error': 'Cannot connect to Ollama. Please make sure Ollama is running on your system. You can start it by running "ollama serve" in a terminal.'
            }), 503
        return jsonify({'error': str(e)}), 500

@app.route('/init-model', methods=['POST'])
def init_model():
    """Initialize Ollama model endpoint"""
    data = request.json
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400
        
    model = data.get('model', 'gemma3:1b')
    
    try:
        # First check if Ollama is running
        try:
            requests.get("http://localhost:11434/api/tags", timeout=2)
        except requests.exceptions.ConnectionError:
            return jsonify({
                'status': 'error',
                'message': 'Cannot connect to Ollama. Please make sure Ollama is running.'
            }), 503

        # Try to initialize the model using the 'run' endpoint
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": "Hi",
                "stream": False
            },
            timeout=5
        )
        
        if response.status_code == 200:
            return jsonify({'status': 'success', 'message': f'Model {model} loaded successfully'})
        elif response.status_code == 404:
            # Model not found, try to pull it
            pull_response = requests.post(
                "http://localhost:11434/api/pull",
                json={"name": model},
                timeout=30
            )
            if pull_response.status_code == 200:
                return jsonify({'status': 'success', 'message': f'Model {model} downloaded and loaded successfully'})
            else:
                return jsonify({
                    'status': 'error',
                    'message': f'Failed to download model {model}. Make sure the model name is correct.'
                }), 500
    except requests.exceptions.ConnectionError:
        return jsonify({
            'status': 'error',
            'message': 'Cannot connect to Ollama. Please make sure Ollama is running.'
        }), 503
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/view/<path:filename>')
def view_file(filename):
    """Serve the generated files with appropriate content type"""
    if not current_output_dir:
        return "No files available", 404
    
    file_path = Path(current_output_dir) / filename
    if not file_path.exists():
        return "File not found", 404
    
    # Get file extension
    ext = file_path.suffix.lower()
    
    # Set content type based on file extension
    content_types = {
        '.md': 'text/plain',
        '.txt': 'text/plain',
        '.json': 'application/json',
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.pdf': 'application/pdf'
    }
    
    content_type = content_types.get(ext, 'text/plain')
    
    # For text-based files, read and return content
    if content_type.startswith('text/') or content_type == 'application/json':
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content, 200, {'Content-Type': content_type}
    
    # For binary files (images, PDFs), use send_from_directory
    return send_from_directory(current_output_dir, filename, mimetype=content_type)

@app.route('/files')
def list_files():
    """List all generated files in the output directory"""
    if not current_output_dir:
        return jsonify({'error': 'No files available'})
    
    files = []
    output_path = Path(current_output_dir)
    if output_path.exists():
        files = [str(f.relative_to(output_path)) for f in output_path.glob('**/*') if f.is_file()]
    
    return jsonify({'files': files})

@app.route('/reset', methods=['POST'])
def reset_session():
    """Reset the current session, clear all data, and restart Ollama."""
    global current_chunks, current_ocr_results, current_pdf_path, current_output_dir
    
    try:
        # Clear global variables
        current_chunks = None
        current_ocr_results = None
        current_pdf_path = None
        
        # Clear output directory if it exists
        if current_output_dir:
            output_path = Path(current_output_dir)
            if output_path.exists():
                import shutil
                shutil.rmtree(output_path)
            output_path.mkdir(exist_ok=True)
        current_output_dir = None
        
        # Clear upload directory
        upload_dir = Path(app.config['UPLOAD_FOLDER'])
        if upload_dir.exists():
            for file in upload_dir.glob('*'):
                try:
                    if file.is_file():
                        file.unlink()
                    elif file.is_dir():
                        shutil.rmtree(file)
                except Exception as e:
                    print(f"Error cleaning up {file}: {e}")
        
        # Check if Ollama is running without trying to initialize any model
        try:
            requests.get("http://localhost:11434/api/tags", timeout=2)
        except:
            pass  # Ignore Ollama connection errors - user will need to initialize model manually
            
        return jsonify({'status': 'success', 'message': 'Session reset successfully'})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)