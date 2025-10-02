from langchain_core.tools import BaseTool
from langchain_core.tools.base import ArgsSchema
from pydantic import BaseModel, Field, PrivateAttr
from typing import Optional
import sys
import os
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.milvus_client import MilvusClient
from repositories.vector_repository import VectorRepository
from RAG.RAG_pipeline import embed_data

class RAGInput(BaseModel):
    query: str = Field(description="query to find relevant information")
    top_k: int = Field(description="number of chunks to return")

class RAGTool(BaseTool):
    name: str = "RAG"
    description: str = "Retrieves relevant information to the given queryfrom MILVUS "
    args_schema: Optional[ArgsSchema] = RAGInput
    return_direct: bool = True
    _repo: VectorRepository = PrivateAttr() 

    def __init__(self,  milvus_client, collection_name):
        super().__init__()
        self._repo = VectorRepository(milvus_client, collection_name, 1536)

    def _embed(self, query: str):
            client = OpenAI(api_key="API_KEY")
            response = client.embeddings.create(model="text-embedding-3-small", input=query)
            return response.data[0].embedding

    def _run(
        self, query: str, top_k: int) -> str:
        embedded_query = self._embed(query)
        self._repo.collection.flush()
        results = self._repo.collection.search([embedded_query], "embedding", {}, top_k, output_fields=["movie_title", "cast", "genres"])
        matches = []
        for hit in results[0]:
            matches.append({
                "movie_title": hit.entity.get("movie_title"),
                "cast": hit.entity.get("cast"),
                "genres": hit.entity.get("genres"),
                "score": hit.distance
            })
        return matches