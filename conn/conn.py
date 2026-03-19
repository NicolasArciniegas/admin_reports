import psycopg2

class Conn:
    def __init__(self) -> None:
        
        self.conn = psycopg2.connect(
            database="biable01",
            user="biable01",
            host="192.168.10.9",
            port="5432",
            password="biable01"
        )

    def query(self, query):
        cursor = self.conn.cursor()
        cursor.execute(query)
        data = cursor.fetchall()
        return data
    
    def close(self):
        self.conn.close()