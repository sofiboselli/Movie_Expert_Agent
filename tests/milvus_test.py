import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.milvus_client import MilvusClient
from repositories.vector_repository import VectorRepository
from RAG.RAG_pipeline import embed_data

client = MilvusClient()
repo = VectorRepository(client, "movie_vectors", 1536)

docs = [
    {
    "title": "102 Dalmatians",
    "year": 2000,
    "cast": [
      "Glenn Close",
      "Gérard Depardieu",
      "Alice Evans"
    ],
    "genres": [
      "Comedy",
      "Family",
      "Crime"
    ],
    "extract": "102 Dalmatians is a 2000 American crime comedy film directed by Kevin Lima and produced by Edward S. Feldman and Walt Disney Pictures. The sequel to the 1996 film 101 Dalmatians, a live-action remake of the 1961 Disney animated film of the same name, it stars Glenn Close reprising her role as Cruella de Vil as she attempts to steal puppies for her \"grandest\" fur coat yet. Glenn Close and Tim McInnerny were the only two actors from the 1996 film to return for the sequel. The film received generally negative reviews from critics and was unable to achieve the box office success of its predecessor, although the film was nominated for the Academy Award for Best Costume Design."
  },
    {
    "title": "28 Days",
    "year": 2000,
    "cast": [
      "Sandra Bullock",
      "Viggo Mortensen"
    ],
    "genres": [
      "Drama",
      "Comedy"
    ],
    "extract": "28 Days is a 2000 American comedy-drama film directed by Betty Thomas and written by Susannah Grant. Sandra Bullock stars as Gwen Cummings, a newspaper columnist obliged to enter rehabilitation for alcoholism. The film costars Viggo Mortensen, Dominic West, Elizabeth Perkins, Azura Skye, Steve Buscemi, and Diane Ladd."
  }
]

embedded_docs = embed_data(docs)
repo.insert_docs(embedded_docs)
print("FOUND: ", repo.search(embedded_docs[0]))