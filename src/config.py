"""
Configuration settings for the RAG Chatbot application
"""
import os
import google.generativeai as genai
from dotenv import load_dotenv
import nltk

# Default configuration values
DEFAULT_CONFIG = {
    "db_path": "data/sqlite_db/chat_app.db",
    "chroma_path": "data/chroma_db",
    "embedding_model": "models/gemini-embedding-001",
    "llm_model": "gemini-2.0-flash",
    "chunk_size": 1024,
    "chunk_overlap": 100
}

def setup_environment():
    """Initialize environment settings and dependencies"""
    # Create necessary directories
    os.makedirs("data/sqlite_db", exist_ok=True)
    os.makedirs("data/chroma_db", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # Load environment variables with absolute path
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_path = os.path.join(base_dir, '.env')
    
    loaded = load_dotenv(dotenv_path=env_path, override=True)
    if not loaded:
        print(f"WARNING: .env file not found at {env_path}")
    
    # Configure Gemini API (Optional if only using OpenRouter)
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        genai.configure(api_key=api_key)
        os.environ["GOOGLE_API_KEY"] = api_key
    else:
        print("WARNING: GOOGLE_API_KEY is not set. Document uploads (Embeddings) will fail.")
    
    # Download NLTK data if needed
    nltk.download('punkt', quiet=True)

def get_db_path():
    """Get the database file path"""
    return os.getenv("DB_PATH", DEFAULT_CONFIG["db_path"])

def get_chroma_path():
    """Get the Chroma DB directory path"""
    return os.getenv("CHROMA_PATH", DEFAULT_CONFIG["chroma_path"])

def get_api_key():
    """Get the Google API key"""
    key = os.getenv("GOOGLE_API_KEY")
    return key.strip() if key else None

def get_embedding_model():
    """Get the embedding model name"""
    return os.getenv("EMBEDDING_MODEL", DEFAULT_CONFIG["embedding_model"])

def get_llm_model():
    """Get the LLM model name"""
    return os.getenv("LLM_MODEL", DEFAULT_CONFIG["llm_model"])

def get_chunking_config():
    """Get text chunking configuration"""
    return {
        "chunk_size": int(os.getenv("CHUNK_SIZE", DEFAULT_CONFIG["chunk_size"])),
        "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", DEFAULT_CONFIG["chunk_overlap"]))
    }

def gemini_pro():
    """Initialize and return the Gemini Pro model"""
    return genai.GenerativeModel(get_llm_model())