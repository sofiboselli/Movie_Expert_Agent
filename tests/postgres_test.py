import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.postgres_client import PostgresClient
from repositories.movie_repository import MovieRepository

db = PostgresClient()
repo = MovieRepository(db)

repo.add_movie("Inception", 2010)
print(repo.get_movies())
