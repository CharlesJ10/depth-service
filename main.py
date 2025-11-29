from datetime import datetime
import os
import logging
import json
import tempfile
import asyncio
import uuid
import threading
from flask import Flask, request, jsonify
from functools import wraps
from werkzeug.utils import secure_filename
import PyPDF2
from supabase import create_client, Client
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredEPubLoader, PyPDFLoader, TextLoader
from langchain.schema import Document
from ebooklib import epub
from ebooklib import ITEM_DOCUMENT
import bs4
from depth_generation_service import DepthGenerationService, DepthGenerationConfig, LLMProvider, LLMModel

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("depth_api_service")

# Initialize Flask app
app = Flask(__name__)

# Initialize Supabase client
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_SERVICE_KEY")
supabase: Client = create_client(supabase_url, supabase_key)

# Initialize depth generation service
depth_config = DepthGenerationConfig(
    provider=LLMProvider(os.getenv("LLM_PROVIDER", "openai")),
    model=LLMModel(os.getenv("LLM_MODEL", "gpt-4-turbo")),
    temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
    max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
    num_depth_levels=int(os.getenv("DEFAULT_DEPTH_LEVELS", "5"))
)
depth_service = DepthGenerationService(config=depth_config)


# Background task queue for asyncio operations
task_queue = []
task_loop = None
thread = None


def start_background_thread():
    """Start a background thread running an asyncio event loop."""
    global thread, task_loop

    if thread is None:
        thread = threading.Thread(target=run_async_loop, daemon=True)
        thread.start()
        logger.info("Background asyncio thread started")


def run_async_loop():
    """Run the asyncio event loop in the background thread."""
    global task_loop

    task_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(task_loop)

    task_loop.run_forever()


def add_task_to_queue(coroutine):
    """Add a coroutine to be executed in the background thread."""
    global task_loop

    if task_loop is None:
        start_background_thread()

    # Schedule the coroutine to run in the background loop
    future = asyncio.run_coroutine_threadsafe(coroutine, task_loop)
    task_queue.append(future)
    return future


async def extract_text_from_pdf(file_path):
    """Extract text content from a PDF file"""
    text = ""
    try:
        with open(file_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                text += page.extract_text() + "\n\n"
        return text
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {str(e)}")
        raise


def get_pdf_page_count(file_path):
    """Get the number of pages in a PDF"""
    try:
        with open(file_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            return len(reader.pages)
    except Exception as e:
        logger.error(f"Error getting PDF page count: {str(e)}")
        return 0


async def process_document_task(document_id, file_path, title, author=None, metadata=None):
    """Background task to process a document and store results in Supabase"""
    try:
        # Load document with LangChain loaders to preserve metadata
        file_extension = os.path.splitext(file_path)[1].lower()
        documents = []

        if file_extension == '.pdf':
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            # Each document will have page number in metadata
        elif file_extension == '.txt':
            loader = TextLoader(file_path)
            documents = loader.load()
            logger.info(
                f"Loaded {len(documents)} text documents from {file_path}")
            # Add character offsets for text files
            for i, doc in enumerate(documents):
                if i > 0:
                    prev_doc = documents[i-1]
                    start_offset = prev_doc.metadata.get('end_offset', 0)
                else:
                    start_offset = 0

                doc.metadata['start_offset'] = start_offset
                doc.metadata['end_offset'] = start_offset + \
                    len(doc.page_content)
        elif file_extension == '.epub':
            # Process EPUB with ebooklib to extract EPUBcfi and proper structure
            documents = []
            try:
                book = epub.read_epub(file_path)
                # Create a direct mapping from item.id to its 0-based index in the spine
                spine_id_to_index = {
                    item_tuple[0]: i for i, item_tuple in enumerate(book.spine)}

                logger.info(
                    f"Processing {len(book.spine)} spine items from EPUB: {file_path}")

                # Define elements to target for creating individual document chunks
                # These are common block-level elements that often represent distinct content pieces.
                # You can adjust this list based on the typical structure of your EPUBs.
                # Adding 'li' can be useful but might create too many small chunks for some books.
                # 'img' and 'table' could be processed to extract alt text or a summary.
                # Modified list for major elements only
                chunk_elements_names = ['h1', 'h2', 'h3',
                                        'h4', 'h5', 'h6', 'section', 'article']

                for item_id, _ in book.spine:
                    item = book.get_item_with_id(item_id)
                    item_spine_index = spine_id_to_index.get(item_id)

                    if item is None or item_spine_index is None:
                        logger.warning(
                            f"Spine item with id '{item_id}' not found or not in spine map. Skipping.")
                        continue

                    # Process only HTML/XHTML content items
                    if item.get_type() != ITEM_DOCUMENT or item.media_type not in ['application/xhtml+xml', 'text/html']:
                        logger.info(
                            f"Skipping non-document spine item: {item.get_name()} of type {item.media_type}")
                        continue

                    logger.info(
                        f"Processing spine item: ID='{item_id}', Name='{item.get_name()}', Index='{item_spine_index}'")

                    try:
                        html_content = item.get_content()
                        # Ensure content is decoded (ebooklib usually returns bytes)
                        if isinstance(html_content, bytes):
                            try:
                                html_content_str = html_content.decode('utf-8')
                            except UnicodeDecodeError:
                                logger.warning(
                                    f"UTF-8 decoding failed for {item.get_name()}, trying latin-1.")
                                html_content_str = html_content.decode(
                                    'latin-1', errors='ignore')
                        # If it's already a string (less common for raw get_content)
                        else:
                            html_content_str = str(html_content)

                        # Use lxml parser for robustness
                        soup = bs4.BeautifulSoup(html_content_str, 'lxml-xml')
                    except Exception as e:
                        logger.error(
                            f"Error parsing HTML content for item {item.get_name()}: {e}", exc_info=True)
                        continue

                    item_title_text = soup.title.string if soup.title else None

                    # Base CFI for this spine item (e.g., /6/0, /6/2, /6/4 ...)
                    # item_spine_index is 0-based.
                    base_cfi_for_spine_item = f"/6/{item_spine_index * 2}"

                    content_chunks_found = False
                    if soup.body:
                        # Find all specified chunkable elements within the body
                        elements_to_process = soup.body.find_all(
                            chunk_elements_names, recursive=True)

                        # If no target elements, treat whole body as one chunk (if body exists)
                        if not elements_to_process:
                            body_text = soup.body.get_text('\n', strip=True)
                            if body_text:
                                # CFI for the body element itself
                                body_path = generate_epub_cfi_element_path(
                                    soup.body, stop_at_tag_name='html')  # Path from html to body
                                # Standard path to html is /2. Path from html to body might be /4 (if head is present and first)
                                # This simplified CFI points to the start of the body.
                                # /1:0 for char 0 of first text node
                                epub_cfi_str = f"{base_cfi_for_spine_item}!/2{body_path}/1:0"

                                doc_metadata = {
                                    'source': file_path,
                                    # Title from the <title> tag of the XHTML page
                                    'epub_title_page': item_title_text,
                                    'page': item_spine_index,
                                    'epub_item_id': item_id,
                                    'epub_href': item.get_name(),
                                    'epub_cfi': epub_cfi_str,
                                    'media_type': item.media_type,
                                    'start_offset': 0,  # Offset within this specific chunk
                                    'end_offset': len(body_text)
                                }
                                documents.append(
                                    Document(page_content=body_text, metadata=doc_metadata))
                                content_chunks_found = True
                        else:
                            for element in elements_to_process:
                                # Skip elements if they are children of other targeted elements already processed higher up,
                                # unless they are sectioning elements themselves (h1-h6, section, article).
                                # This avoids redundant chunking (e.g. a <p> inside a <div> if both are targeted).
                                # This logic can be sophisticated; for now, we process all found.
                                # A more advanced check:
                                if any(p in chunk_elements_names for p in [parent.name for parent in element.parents if hasattr(parent, 'name')]):
                                    # Allow nested headings/sections
                                    if element.name not in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'section', 'article']:
                                        continue

                                element_text = element.get_text(
                                    '\n', strip=True)
                                if not element_text:  # Skip empty elements
                                    continue

                                content_chunks_found = True

                                # Generate CFI part for the element relative to the body
                                path_within_body = generate_epub_cfi_element_path(
                                    element, stop_at_tag_name='body')

                                # Construct the full CFI:
                                # Base -> ! -> Path to HTML (/2) -> Path to Body (e.g., /4) -> Path within Body -> Character offset (:0)
                                # Assuming standard <html> -> <head> -> <body> structure for path to body:
                                # <html> is /2 from doc root. <body> is usually /4 from <html> root (after <head>).
                                # :0 indicates start of the element's content
                                specific_cfi_part = f"!/2/4{path_within_body}:0"

                                full_cfi = base_cfi_for_spine_item + specific_cfi_part

                                doc_metadata = {
                                    'source': file_path,
                                    'epub_title_page': item_title_text,
                                    'page': item_spine_index,
                                    'epub_item_id': item_id,
                                    'epub_href': item.get_name(),
                                    'epub_cfi': full_cfi,
                                    'media_type': item.media_type,
                                    'start_offset': 0,  # Offset within this specific chunk
                                    'end_offset': len(element_text)
                                }
                                logger.info(
                                    f"Adding document chunk for element: {element.name}, meta: {doc_metadata}")
                                documents.append(
                                    Document(page_content=element_text, metadata=doc_metadata))

                    if not content_chunks_found:
                        # Fallback for items that might not have a body or recognizable chunk elements (e.g., SVG title pages)
                        # Or if the body was empty or only contained non-chunkable elements
                        full_item_text = soup.get_text('\n', strip=True)
                        if full_item_text:
                            # Generic CFI for the start of the content file
                            # Point to start of <html>'s first child's content
                            epub_cfi_str = f"{base_cfi_for_spine_item}!/2/1:0"
                            doc_metadata = {
                                'source': file_path,
                                'epub_title_page': item_title_text,
                                'page': item_spine_index,
                                'epub_item_id': item_id,
                                'epub_href': item.get_name(),
                                'epub_cfi': epub_cfi_str,
                                'media_type': item.media_type,
                                'start_offset': 0,
                                'end_offset': len(full_item_text)
                            }
                            documents.append(
                                Document(page_content=full_item_text, metadata=doc_metadata))
                        else:
                            logger.info(
                                f"Spine item {item.get_name()} yielded no text content after parsing.")

                # If no documents were created through direct parsing, fall back to UnstructuredEPubLoader
                if not documents:
                    logger.info(
                        f"Falling back to UnstructuredEPubLoader for {file_path}")
                    loader = UnstructuredEPubLoader(file_path)
                    documents = loader.load()

                    # Add basic metadata for fallback documents
                    for i, doc in enumerate(documents):
                        doc.metadata['page'] = i
                        doc.metadata['start_offset'] = 0 if i == 0 else documents[i -
                                                                                  1].metadata.get('end_offset', 0)
                        doc.metadata['end_offset'] = doc.metadata['start_offset'] + \
                            len(doc.page_content)
            except Exception as e:
                # Log the error but continue with UnstructuredEPubLoader as fallback
                logger.error(
                    f"Error processing EPUB with ebooklib: {str(e)}", exc_info=True)
                loader = UnstructuredEPubLoader(file_path)
                documents = loader.load()

                # Add basic metadata for fallback documents
                for i, doc in enumerate(documents):
                    doc.metadata['page'] = i
                    doc.metadata['start_offset'] = 0 if i == 0 else documents[i -
                                                                              1].metadata.get('end_offset', 0)
                    doc.metadata['end_offset'] = doc.metadata['start_offset'] + \
                        len(doc.page_content)

        logger.info(
            f"DEBUG: Final 'documents' list content before depth service: {documents}")

        if not documents:
            raise ValueError(
                f"No content extracted from document: {file_path}")

        # Update document status to processing
        supabase.table('documents').update(
            {"status": "processing"}).eq("id", document_id).execute()

        # Process document with depth service
        depth_doc = await depth_service.process_document_with_optimal_depth(
            documents=documents,
            title=title,
            author=author,
            metadata=metadata
        )

        # Store each section in Supabase
        section_data = []
        for section in depth_doc.sections:
            section_dict = section.to_dict()
            section_data.append({
                "document_id": document_id,
                "section_id": section_dict["section_id"],
                "depth_level": section_dict["depth_level"],
                "content": section_dict["content"],
                "parent_id": section_dict["parent_id"],
                "position": section_dict["metadata"].get("position", 0),
                "source_location": json.dumps({
                    # Extract source location metadata
                    "page": section_dict["metadata"].get("page", 0),
                    "start_offset": section_dict["metadata"].get("start_offset", 0),
                    "end_offset": section_dict["metadata"].get("end_offset", 0),
                    # Add any other source metadata that might be useful
                }),
                "metadata": json.dumps(section_dict["metadata"])
            })

        # Insert sections in batches to avoid request size limitations
        batch_size = 50
        for i in range(0, len(section_data), batch_size):
            batch = section_data[i:i + batch_size]
            supabase.table('document_sections').insert(batch).execute()

        # Update document status to ready
        supabase.table('documents').update({
            "status": "ready",
            "is_processed": True,
            "metadata": json.dumps(depth_doc.metadata),
            "reading_progress_by_depth": json.dumps({str(i): 0.0 for i in range(depth_doc.metadata.get("num_depth_levels", 1))})
        }).eq("id", document_id).execute()

        logger.info(f"Document {document_id} processed successfully")
    except Exception as e:
        logger.error(
            f"Error processing document {document_id}: {str(e)}", exc_info=True)
        # Update document status to error
        error_metadata = {"error": str(e)}
        try:
            # We need to make sure this update happens even if an error occurs during processing
            supabase.table('documents').update({
                "status": "error",
                "is_processed": False,
                "metadata": json.dumps(error_metadata)
            }).eq("id", document_id).execute()
            logger.info(f"Document {document_id} status updated to error")
        except Exception as update_error:
            logger.error(
                f"Failed to update document status: {str(update_error)}")
    finally:
        # Clean up temporary file if it exists
        try:
            if os.path.exists(file_path):
                os.unlink(file_path)
                logger.info(f"Temporary file {file_path} deleted")
        except Exception as cleanup_error:
            logger.error(
                f"Error cleaning up temporary file: {str(cleanup_error)}")


def generate_epub_cfi_element_path(element, stop_at_tag_name='body'):
    """
    Generates a CFI path component for an element, relative to an ancestor (e.g., 'body').
    The path is built from the stop_at_tag_name's children down to the element.
    Example output: "/2/4[para-1]" or "/6"
    """
    path_parts = []
    curr = element

    # Traverse upwards from the element to just before the stop_at_tag or document root
    while curr and curr.name != stop_at_tag_name and curr.parent and curr.parent.name != '[document]':
        element_id = curr.get('id')

        # Count preceding ELEMENT siblings to determine index
        idx = 1
        prev_sibling = curr.previous_sibling
        while prev_sibling:
            if hasattr(prev_sibling, 'name'):  # Is an element node
                idx += 1
            prev_sibling = prev_sibling.previous_sibling

        step = f"/{idx * 2}"  # CFI step (2 * 1-based index)
        if element_id:
            step += f"[{element_id}]"  # Append ID assertion if present

        path_parts.insert(0, step)
        curr = curr.parent
        # If the loop brought us to the stop_at_tag itself, we've gone one step too far for path *within* stop_at_tag
        if curr and curr.name == stop_at_tag_name:
            break

    return "".join(path_parts)


def require_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get('Authorization', '')
        if not auth_header.startswith('Bearer '):
            return jsonify({"error": "Missing authorization header"}), 401

        token = auth_header.replace('Bearer ', '')
        try:
            # Verify JWT with Supabase
            headers = {'Authorization': f'Bearer {token}'}
            user_response = supabase.auth.get_user(token)
            request.user_id = user_response.user.id
        except Exception as e:
            logger.warning(f"Auth verification failed: {e}")
            return jsonify({"error": "Invalid or expired token"}), 401
        return f(*args, **kwargs)
    return decorated


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy"})


@app.route('/process', methods=['POST'])
@require_auth
def process_document():
    """Endpoint to handle document processing requests"""
    try:
        # Check if the request has the required fields
        data = request.get_json()

        if not data or not all(k in data for k in ['document_id', 'user_id', 'file_path']):
            return jsonify({"error": "Missing required fields: document_id, user_id, file_path"}), 400

        document_id = data['document_id']
        user_id = data['user_id']
        file_path = data['file_path']

        # Check if document exists in database
        doc_result = supabase.table('documents').select(
            '*').eq('id', document_id).execute()
        if not doc_result.data:
            return jsonify({"error": "Document not found"}), 404

        document = doc_result.data[0]

        # Download file from Supabase storage to temp location
        try:
            file_data = supabase.storage.from_("documents").download(file_path)
            file_extension = os.path.splitext(file_path)[1].lower()

            # Create temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp:
                tmp.write(file_data)
                temp_file_path = tmp.name

        except Exception as e:
            logger.error(f"Error downloading file from storage: {str(e)}")
            return jsonify({"error": "Failed to download document"}), 500

        # Start processing task in background
        add_task_to_queue(process_document_task(
            document_id=document_id,
            file_path=temp_file_path,
            title=document['title'],
            author=document.get('author'),
            metadata=document.get('metadata', {})
        ))

        logger.info(f"Processing request accepted for document {document_id}")
        return jsonify({
            "message": "Processing request accepted",
            "document_id": document_id
        })

    except Exception as e:
        logger.error(
            f"Error starting document processing: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    # Start the background thread for async tasks
    start_background_thread()

    # Start the Flask app
    port = int(os.getenv("PORT", 8080))
    app.run(host='0.0.0.0', port=port)
