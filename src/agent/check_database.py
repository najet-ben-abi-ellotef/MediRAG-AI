
import sqlite3
from pathlib import Path

DB_PATH = Path("data/sql/neuromind.db")

connection = sqlite3.connect(DB_PATH)
cursor = connection.cursor()

cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    AND name NOT LIKE 'sqlite_%'
""")

tables = cursor.fetchall()

print("\n===== VERIFICATION DE LA BASE =====")

for table in tables:
    table_name = table[0]

    cursor.execute(f"SELECT COUNT(*) FROM [{table_name}]")
    count = cursor.fetchone()[0]

    print(f"{table_name} : {count} enregistrement(s)")

connection.close()
