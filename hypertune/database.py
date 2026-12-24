import math
import sqlite3


class Database:
    @staticmethod
    def _validate_prompt(prompt):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 10_000:
            raise ValueError("prompt must contain 1 to 10000 characters")

    @staticmethod
    def _validate_number(name, value, minimum, maximum):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not minimum <= value <= maximum):
            raise ValueError(f"invalid {name}")

    def __init__(self, db_name="hypertune.db"):
        self.conn = sqlite3.connect(db_name)
        self.create_tables()

    def create_tables(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY,
                prompt TEXT,
                output TEXT,
                temperature REAL,
                top_p REAL,
                score REAL
            )
        """)

    def insert_result(self, prompt, output, temperature, top_p, score):
        self._validate_prompt(prompt)
        if not isinstance(output, str) or not output.strip() or len(output) > 100_000:
            raise ValueError("output must contain 1 to 100000 characters")
        self._validate_number("temperature", temperature, 0, 2)
        self._validate_number("top_p", top_p, 0, 1)
        self._validate_number("score", score, 0, 1)
        self.conn.execute("""
            INSERT INTO results (prompt, output, temperature, top_p, score)
            VALUES (?, ?, ?, ?, ?)
        """, (prompt, output, temperature, top_p, score))
        self.conn.commit()

    def get_best_params(self, prompt):
        """Return the best stored settings for an exact prompt, or None.

        The most recently inserted row wins a score tie. No semantic prompt
        matching is performed.
        """
        self._validate_prompt(prompt)
        row = self.conn.execute(
            """SELECT temperature, top_p FROM results
               WHERE prompt = ? AND score BETWEEN 0 AND 1
                 AND temperature BETWEEN 0 AND 2 AND top_p BETWEEN 0 AND 1
               ORDER BY score DESC, id DESC LIMIT 1""",
            (prompt,),
        ).fetchone()
        if row is None:
            return None
        return {"temperature": row[0], "top_p": row[1]}
