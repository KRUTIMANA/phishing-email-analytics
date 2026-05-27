import sqlite3

DB_PATH = "/home/kruti/phishing_analysis.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# Находим все строки, которые начинаются с нашей заглушки, и сбрасываем их
print("🧹 Очищаем базу от тестовой заглушки...")
cursor.execute("UPDATE emails SET `Email_Text_RU` = NULL WHERE `Email_Text_RU` LIKE '[Переведено]%'")

conn.commit()
print(f"✅ База очищена! Изменено строк: {cursor.rowcount}")
conn.close()