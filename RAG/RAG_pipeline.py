import json
import ast, os
import sys
import time
from openai import OpenAI
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(script_dir))

from repositories.vector_repository import VectorRepository
from services.milvus_client import MilvusClient

def load_data():
    data = []
    wikipedia_data_dir = os.path.join(script_dir, 'wikipedia-movie-data')
    
    for filename in os.listdir(wikipedia_data_dir):
        file_path = os.path.join(wikipedia_data_dir, filename)
        if os.path.isfile(file_path) and 'movies-' in filename:
            with open(file_path, 'r') as f:
                raw = json.load(f)
                for i in range(len(raw)):
                    data.append({key:value for key, value in raw[i].items() if key not in ["thumbnail", "thumbnail_width", "thumbnail_height", "href"]})
    return data

def chunk_text(text, chunk_size=100, overlap=10):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))
    return chunks

def chunk_data(data):
    chunked_data = []
    for movie in data:
        if "extract" in movie:
            chunks = chunk_text(movie["extract"])
            for idx, chunk in enumerate(chunks):
                chunked_data.append({**movie, "extract": chunk, "chunk_idx": idx})
        else: 
            chunked_data.append(movie)
    return chunked_data

def embed_data(data):
    client = OpenAI(api_key="API_KEY")
    embedded_data = []
    for movie in data:
        prepared_text = (f"Title: {movie.get('title', '')}. " f"Actors: {', '.join(movie.get('cast', []))}. " f"Genre: {movie.get('genres', '')}. " f"Description: {movie['extract'] if 'extract' in movie else ''}")
        response = client.embeddings.create(model="text-embedding-3-small", input=prepared_text)
        embedding = response.data[0].embedding
        embedded_data.append({**movie, "embedding": embedding})
    return embedded_data

def embed_data_batch(data, batch_size=100):
    client = OpenAI(api_key="API_KEY")
    embedded_data = []
    total = len(data)
    start_time = time.time()

    for i in range(0, len(data), batch_size):
        batch = data[i:i + batch_size]
        inputs = [f"Title: {movie.get('title', '')}. " f"Actors: {', '.join(movie.get('cast', []))}. " f"Genre: {movie.get('genres', '')}. " f"Description: {movie.get('extract', '')}" for movie in batch]

        response = client.embeddings.create(model="text-embedding-3-small", input=inputs)

        for movie, emb in zip(batch, response.data):
            embedded_data.append({**movie, "embedding": emb.embedding})
        
        # Progress info
        elapsed = time.time() - start_time
        completed = i + len(batch)
        avg_time_per_batch = elapsed / ((i // batch_size) + 1)
        remaining_batches = (total - completed) / batch_size
        eta = remaining_batches * avg_time_per_batch

        print(f"Processed {completed}/{total} movies — elapsed: {elapsed:.1f}s — ETA: {eta:.1f}s")


    return embedded_data


def upload_data(data):
    client = MilvusClient()
    milvus_db = VectorRepository(client, "movie_vectors", 1536)
    milvus_db.insert_docs(data)

def ingest_pipeline(first_time=False):
    if first_time:
        data = load_data()
        chunked_data = chunk_data(data)
        embedded_data = embed_data_batch(chunked_data)
        embedded_data_dir = os.path.join(script_dir, 'embedded.txt')
        with open(embedded_data_dir, 'w+') as f:
            for items in data:
                f.write('%s\n' %items)
        f.close()  
    else:
        embedded_data = []
        with open(os.path.join(script_dir, 'embedded.txt'), 'r') as f:
            for line in f:
                embedded_data.append(ast.literal_eval(line.strip()))
    upload_data(embedded_data)
    print("Data uploaded to Milvus")


if __name__ == "__main__":
    first_time = False
    ingest_pipeline(first_time)