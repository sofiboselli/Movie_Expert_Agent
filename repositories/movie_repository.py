class MovieRepository:
    def __init__(self, db_client):
        self.db = db_client

        self.db.execute("""
        CREATE TABLE IF NOT EXISTS movies (
            id SERIAL PRIMARY KEY,
            title VARCHAR(255) NOT NULL,
            year INT
        );
        """)

    def add_movie(self, title, year):
        query = "INSERT INTO movies (title, year) VALUES (%s, %s);"
        self.db.execute(query, (title, year))

    def get_movies(self):
        return self.db.execute("SELECT * FROM movies;")
