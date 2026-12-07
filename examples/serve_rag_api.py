"""Start the local persistent RAG API with Ollama and embedded Qdrant."""
import os

import uvicorn

from llm_lab.api import create_app
from llm_lab.ollama_provider import OllamaProvider
from llm_lab.qdrant_store import QdrantChunkStore

provider = OllamaProvider()
store = QdrantChunkStore(path=os.getenv("QDRANT_PATH", ".qdrant"),
                         collection=os.getenv("QDRANT_COLLECTION", "knowledge_base"))
app = create_app(store, provider)

if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
