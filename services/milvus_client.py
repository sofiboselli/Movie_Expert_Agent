from pymilvus import connections, Collection, utility

class MilvusClient:
    def __init__(self, host="localhost", port="19530"):
        connections.connect("default", host=host, port=port)

    def create_collection(self, name, fields):
        if not utility.has_collection(name):
            collection = Collection(name, fields)
            return collection
        return Collection(name)