from dotenv import load_dotenv
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from google import genai
import os

load_dotenv()

# Gemini API key
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
# Gemini embedding model
EMBED_MODEL = "models/gemini-embedding-001"  # Adjust if needed
EMBED_DIM = 3072

# Splitter for PDF text
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_KEY)

def load_and_chunk_pdf(path: str):
    """Load a PDF file and split it into text chunks."""
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of texts using Gemini. Returns list of vectors."""
    # Try the common SDK method shapes, fall back robustly
    # Many SDKs: client.models.embed_content(model=..., contents=[...])
    try:
        resp = client.models.embed_content(model=EMBED_MODEL, contents=texts)
        embeddings = []
        for item in resp.embeddings:
            vec = getattr(item, "values", None) or getattr(item, "embedding", None) or getattr(item, "value", None)
            if vec is None:
                # item might be a dict
                if isinstance(item, dict):
                    vec = item.get("values") or item.get("embedding") or item.get("value")
            embeddings.append(vec)
        return embeddings
    except AttributeError:
        # Maybe the installed SDK version exposes a different name - try embed or embeddings
        try:
            resp = client.embed(model=EMBED_MODEL, input=texts)
            # resp may be a dict-like structure
            embeddings = []
            items = getattr(resp, "data", None) or resp
            for item in items:
                if isinstance(item, dict):
                    vec = item.get("embedding") or item.get("values") or item.get("value")
                else:
                    vec = getattr(item, "embedding", None) or getattr(item, "values", None)
                embeddings.append(vec)
            return embeddings
        except Exception as e:
            # Let the exception surface, but provide helpful context
            raise RuntimeError("Embedding call failed - check your google-genai SDK version and embedding model name") from e
    except Exception as ex:
        raise RuntimeError("Embedding call failed - unexpected SDK response") from ex
