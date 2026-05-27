import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score

DB_PATH = "/home/kruti/phishing_analysis.db"
conn = sqlite3.connect(DB_PATH)

test_df = pd.read_sql_query("SELECT * FROM emails LIMIT 1", conn)
columns = test_df.columns.tolist()
print(f"📌 Названия колонок в твоей базе данных: {columns}")

possible_names = ['label', 'class', 'target', 'prediction', 'status', 'phishing', 'output']
target_column = None

for col in columns:
    if col.lower().strip() in possible_names:
        target_column = col
        break

if not target_column:
    text_cols = ['Unnamed: 0', 'Email Text', 'Email_Text_RU']
    remaining_cols = [c for c in columns if c not in text_cols]
    if remaining_cols:
        target_column = remaining_cols[0]

if not target_column:
    print("\n❌ Ошибка: Скрипт не смог автоматически определить колонку с метками класса (0 или 1).")
    print(f"Пожалуйста, посмотри на этот список колонок: {columns} и впиши нужную вручную.")
    conn.close()
    sys.exit(1)

print(f"🎯 Автоматически выбрана целевая колонка меток: `{target_column}`")

query = f"SELECT `Email_Text_RU`, `{target_column}` FROM emails WHERE `Email_Text_RU` IS NOT NULL AND `Email_Text_RU` != ''"
df = pd.read_sql_query(query, conn)
conn.close()

print(f"📊 Загружено строк для обучения: {len(df)}")

X_raw = df['Email_Text_RU']
y = df[target_column]

print("🔤 Векторизация текста с помощью TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X_raw)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
print(f"📈 Обучающая выборка (80%): {X_train.shape[0]} строк")
print(f"📉 Тестовая выборка (20%): {X_test.shape[0]} строк")

print("🚀 Обучение модели Градиентного бустинга (Gradient Boosting)... Это может занять пару минут...")
model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)

print("🧠 Тестирование обученной модели...")
y_pred = model.predict(X_test)

print("\n" + "="*20 + " РЕЗУЛЬТАТЫ И МЕТРИКИ " + "="*20)
print(f"Общая точность (Accuracy): {accuracy_score(y_test, y_pred):.4f}\n")
print("Детальный отчет по метрикам (Precision, Recall, F1-Score):")
print(classification_report(y_test, y_pred))
print("="*62)