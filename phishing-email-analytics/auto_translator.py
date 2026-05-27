import sqlite3
import pandas as pd
import time
import sys
import re
from deep_translator import GoogleTranslator

DB_PATH = "/home/kruti/phishing_analysis.db"
BATCH_SIZE = 15 

def translate_text(text):
    if not text or str(text).strip() == "":
        return None
    
    clean_text = str(text).strip()
    clean_text = re.sub(r'[^\w\s\d.,!?@_\-""\'\']', '', clean_text) 
    
    text_to_translate = clean_text[:600]
    
    if not text_to_translate.strip():
        return None

    try:
        return GoogleTranslator(source='en', target='ru').translate(text_to_translate)
    except Exception as e:
        return None

def main():
    print("🚀 Запуск переводчика с автоматической очисткой мусора...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM emails 
        WHERE `Email Text` IS NULL 
           OR TRIM(`Email Text`) = '' 
           OR TRIM(`Email Text`) = '\n' 
           OR TRIM(`Email Text`) = '\r\n'
    """)
    deleted_rows = cursor.rowcount
    if deleted_rows > 0:
        print(f"🧹 Удалено пустых/мусорных строк из базы: {deleted_rows}")
        conn.commit()

    query = "SELECT `Unnamed: 0`, `Email Text` FROM emails WHERE `Email_Text_RU` IS NULL OR `Email_Text_RU` = ''"
    df_todo = pd.read_sql_query(query, conn)
    
    total_todo = len(df_todo)
    if total_todo == 0:
        print("[УСПЕХ] Все оставшиеся строки в базе уже обработаны!")
        conn.close()
        return

    print(f"📋 Строк без перевода (после чистки): {total_todo}")
    success_count = 0
    
    try:
        for i in range(0, total_todo, BATCH_SIZE):
            batch = df_todo.iloc[i:i+BATCH_SIZE]
            
            for idx, row in batch.iterrows():
                row_id = row['Unnamed: 0']
                ru_text = translate_text(row['Email Text'])
                
                if ru_text:
                    cursor.execute(
                        "UPDATE emails SET `Email_Text_RU` = ? WHERE `Unnamed: 0` = ?",
                        (ru_text, row_id)
                    )
                    success_count += 1
            
            conn.commit()
            progress = (i + len(batch)) / total_todo * 100
            sys.stdout.write(f"\rПрогресс: {progress:.1f}% | Готово писем: {success_count}")
            sys.stdout.flush()
            
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n\n🛑 Остановлено пользователем.")
        conn.commit()
        conn.close()
        sys.exit(0)

    conn.commit()
    conn.close()

if __name__ == "__main__":
    main()
    print(f"\n\n🎉 [УСПЕХ] Пакетная сессия полностью завершена!")
    print(f"💾 База данных проверена, очищена и обновлена.")