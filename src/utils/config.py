import os
from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("MODEL_NAME")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
TOP_K = int(os.getenv("TOP_K", 3))

VECTOR_DB_PATH = "vectorstore/faiss_index"

CHUNK_SIZE = 400
