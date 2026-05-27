import pandas as pd
import sqlite3

csv_file = 'Phishing_Email.csv'
db_file = 'phishing_analysis.db'

print("Начинаю загрузку...")
df = pd.read_csv(csv_file)
df = df.dropna(subset=['Email Text'])

conn = sqlite3.connect(db_file)
df.to_sql('emails', conn, if_exists='replace', index=False) 
conn.close()

print(f"Готово! Загружено {len(df)} строк.")