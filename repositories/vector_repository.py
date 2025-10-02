from pymilvus import DataType, FieldSchema, CollectionSchema, utility, Collection

def truncate_utf8(text, max_bytes=512):
    if not text:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


class VectorRepository:
    def __init__(self, milvus_client, collection_name, emb_dim):
        # Collection(name=collection_name).drop()
        if not utility.has_collection(collection_name=collection_name):
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=emb_dim),
                FieldSchema(name="movie_title", dtype=DataType.VARCHAR, max_length=512),
                FieldSchema(name="genres", dtype=DataType.VARCHAR, max_length=512),
                FieldSchema(name="cast", dtype=DataType.VARCHAR, max_length=512)
            ]
            schema = CollectionSchema(fields, description="Movie embeddings")

            self.collection = Collection(name=collection_name, schema=schema)
        else: 
            self.collection = Collection(name=collection_name)
        index_params = {
            "metric_type": "L2",        # distance metric: L2 = Euclidean
            "index_type": "IVF_FLAT",   # type of index
            "params": {"nlist": 128}    # parameter for index (default is fine)
        }
        self.collection.create_index("embedding", index_params)
        self.collection.flush()
        self.collection.load()

    def insert_docs(self, docs, batch_size=500):
        for i in range(0, len(docs), batch_size):
            batch = docs[i:i + batch_size]
            insert_data = [
                [v["embedding"] for v in batch],                 # embedding already a list of floats
                [v["title"] for v in batch],                     # movie_title
                [truncate_utf8(", ".join(v.get("genres", []))) for v in batch], # genres
                [truncate_utf8(", ".join(v.get("cast", []))) for v in batch]  # actors
            ]
            self.collection.insert(insert_data)
            print(f"Inserted batch {i//batch_size + 1}")


    def search(self, query_doc, top_k=2):
        results = self.collection.search([query_doc["embedding"]], "embedding", {}, top_k, output_fields=["movie_title"])
        matches = []
        for hit in results[0]:
            matches.append({
                "id": hit.id,
                "distance": hit.distance,
                "movie_title": hit.entity.get("movie_title")
            })
        return matches

