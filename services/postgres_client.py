import psycopg2
from psycopg2.extras import RealDictCursor

class PostgresClient:
    def __init__(self, host="localhost", port=5432, user="myuser", password="mysecretpassword", db="mydatabase"):
        self.conn = psycopg2.connect(
            host=host, port=port, user=user, password=password, dbname=db
        )

    def execute(self, query, params=None):
        with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, params)
            if cur.description:
                return cur.fetchall()
            self.conn.commit()