import streamlit as st
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import numpy as np
import re
import os
import sys

sns.set_theme(style="darkgrid")
plt.rcParams.update({
    'text.color': 'white',
    'axes.labelcolor': 'white',
    'xtick.color': 'white',
    'ytick.color': 'white',
    'figure.facecolor': '#0e1117',
    'axes.facecolor': '#1f242d'
})

st.set_page_config(
    page_title="Phishing Analytics Pro (RU)", 
    layout="wide", 
    page_icon="🕵️",
    initial_sidebar_state="expanded"
)

DB_PATH = "/home/kruti/phishing_analysis.db"

TRIGGER_WORDS = [
    'срочно', 'аккаунт', 'подтвердить', 'ограничен', 'победитель', 
    'деньги', 'кликни', 'немедленно', 'безопасность', 'заблокирован', 
    'бонус', 'забрать', 'подарок', 'пароль', 'вход', 'внимание', 
    'выигрыш', 'карта', 'счет', 'обновление', 'авторизация'
]

if 'prob' not in st.session_state:
    st.session_state.prob = None
if 'user_text' not in st.session_state:
    st.session_state.user_text = ""
if 'history' not in st.session_state:
    st.session_state.history = []

if 'cache_cleared' not in st.session_state:
    try:
        st.cache_resource.clear()
        st.session_state.cache_cleared = True
    except Exception as e:
        print(f"Системное уведомление кэша: {e}")

@st.cache_resource
def load_and_train_model():
    """
    Выполняет чтение базы данных, интеллектуальную фильтрацию артефактов перевода,
    формирование гибридного датасета и обучение пары TF-IDF + Random Forest.
    """
    if not os.path.exists(DB_PATH):
        st.error(f"Критическая ошибка: Файл базы данных не обнаружен по пути {DB_PATH}")
        return None, None, 0
    
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM emails")
        total_rows_in_db = cursor.fetchone()[0]

        df = pd.read_sql_query("SELECT `Email Text`, `Email_Text_RU`, `Email Type` FROM emails", conn)
        conn.close()
    except Exception as db_err:
        st.error(f"Ошибка при чтении таблиц SQLite: {db_err}")
        return None, None, 0

    df['clean_ru'] = df['Email_Text_RU'].astype(str).str.strip()

    def determine_final_text(row):
        ru_val = row['clean_ru']
        if pd.isna(row['Email_Text_RU']) or ru_val == "" or ru_val.lower() == "none" or ru_val.lower() == "null":
            return row['Email Text']
        if ru_val.startswith('[Переведено]') or len(ru_val) <= 5:
            return row['Email Text']
        return row['Email_Text_RU']
    
    df['final_text'] = df.apply(determine_final_text, axis=1)

    df = df.dropna(subset=['final_text'])

    df['label'] = df['Email Type'].apply(lambda x: 1 if x == 'Phishing Email' else 0)
    
    vectorizer = TfidfVectorizer(max_features=3000, stop_words=None)
    X = vectorizer.fit_transform(df['final_text'].astype(str))
    y = df['label']

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X, y)
    
    gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    gb_model.fit(X, y)
    
    return vectorizer, (rf_model, gb_model), total_rows_in_db

vectorizer, models, db_size = load_and_train_model()
rf_model, gb_model = models if models else (None, None)

def highlight_words(text, trigger_words):
    """
    Размечает текст HTML-тегами для визуального выделения опасных слов-маркеров.
    """
    words = text.split()
    highlighted_text = []
    
    for word in words:
        clean_word = re.sub(r'[^\w]', '', word).lower()
        if clean_word in [w.lower() for w in trigger_words]:
            highlighted_text.append(
                f'<mark style="background-color: #FF5252; color: white; '
                f'padding: 2px 6px; border-radius: 4px; font-weight: bold;">{word}</mark>'
            )
        else:
            highlighted_text.append(word)
            
    return " ".join(highlighted_text)

st.title("🕵️ Phishing Email Stylometry & AI (Русская версия)")
st.info(f"📊 Подключенная БД: `{DB_PATH}` | Общий объём обучающей выборки ИИ: **{db_size}** писем")

col_input, col_stats = st.columns([1, 1])

with col_input:
    st.subheader("📥 Ввод данных для экспертизы")
    email_text = st.text_area(
        "Вставьте подозрительный текст сообщения (система поддерживает русский язык):", 
        value=st.session_state.user_text, 
        height=280,
        placeholder="Уважаемый клиент! Ваш аккаунт заблокирован, срочно подтвердите пароль..."
    )
    
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🚀 Запустить ИИ-Анализ", use_container_width=True):
            if email_text.strip():
                st.session_state.user_text = email_text

                test_vec = vectorizer.transform([email_text])
                rf_prob = rf_model.predict_proba(test_vec)[0][1]
                gb_prob = gb_model.predict_proba(test_vec)[0][1]
                
                st.session_state.prob = (rf_prob + gb_prob) / 2
                
                st.session_state.rf_prob = rf_prob
                st.session_state.gb_prob = gb_prob
                
                res_label = "ФИШИНГ" if st.session_state.prob > 0.5 else "БЕЗОПАСНО"
                
                st.session_state.history.insert(0, {
                    "text": email_text,
                    "result": res_label, 
                    "score": f"{st.session_state.prob:.2%}",
                    "score_raw": st.session_state.prob,
                    "rf_prob": rf_prob,
                    "gb_prob": gb_prob
                })
                st.rerun()
            else:
                st.warning("Предупреждение: Невозможно проанализировать пустой текст. Введите данные.")
                
    with c2:
        if st.button("🧹 Очистить терминал", use_container_width=True):
            st.session_state.history = []
            st.session_state.prob = None
            st.session_state.user_text = ""
            st.rerun()

with col_stats:
    st.subheader("🎯 Результаты комплексной экспертизы")
    
    if st.session_state.prob is not None:
        p = st.session_state.prob
        confidence_level = p if p > 0.5 else (1 - p)

        st.write(f"**Итоговая ансамблевая уверенность системы:** `{confidence_level:.2%}`")
        st.progress(confidence_level)
        
        st.markdown(f"""
        <div style="font-size: 0.85rem; color: #888; margin-top: -10px; margin-bottom: 15px;">
        🤖 Random Forest: <b>{st.session_state.get('rf_prob', 0):.2%}</b> | 
        🚀 Gradient Boosting: <b>{st.session_state.get('gb_prob', 0):.2%}</b>
        </div>
        """, unsafe_allow_html=True)

        if p > 0.5:
            st.error(f"### 🚩 ВНИМАНИЕ: ОБНАРУЖЕН ФИШИНГ (Вероятность: {p:.2%})")
            st.subheader("🔍 Семантический анализ опасных маркеров:")
            
            highlighted = highlight_words(email_text, TRIGGER_WORDS)
            st.markdown(
                f'<div style="border: 1px solid #FF5252; padding: 15px; background-color: #2b1b1b; '
                f'border-radius: 8px; line-height: 2; color: #ffcccc;">{highlighted}</div>', 
                unsafe_allow_html=True
            )
            
            st.warning("""
            **📋 Инструкция по минимизации рисков ИБ:**
            1. **Категорический запрет:** Не кликайте по встроенным ссылкам и URL-адресам.
            2. **Верификация заголовков:** Изучите технический адрес отправителя на предмет спуфинга.
            3. **Целостность данных:** Ни при каких условиях не передавайте аутентификационные токены.
            """)
            
            target_correct_label = "Safe Email"
            button_text = "❌ Ошибка ИИ! Отметить как ЛОЖНОЕ СРАБАТЫВАНИЕ и записать как Безопасное"
        else:
            st.success(f"### ✅ СТАТУС: СООБЩЕНИЕ БЕЗОПАСНО (Вероятность фишинга: {p:.2%})")
            
            found_triggers = [w for w in TRIGGER_WORDS if w in email_text.lower()]
            if found_triggers:
                st.warning(f"⚠️ **Внимание: Выявлены потенциальные маркеры легитимного спама:** {', '.join(found_triggers)}")
            else:
                st.info("Лингвистические аномалии и паттерны фишинг-сценариев в тексте не обнаружены.")
                
            target_correct_label = "Phishing Email"
            button_text = "⚠️ Ошибка ИИ! Пропуск атаки! Записать в базу данных как ФИШИНГ"

        st.markdown("---")
        st.caption("🛠️ **Коррекция классификатора (Обучение на ошибках):**")
        
        if st.button(button_text, use_container_width=True, type="secondary"):
            if st.session_state.user_text.strip():
                try:
                    conn = sqlite3.connect(DB_PATH)
                    cursor = conn.cursor()
                    
                    cursor.execute("SELECT MAX(`Unnamed: 0`) FROM emails")
                    max_idx = cursor.fetchone()[0]
                    
                    next_idx = int(max_idx) + 1 if max_idx is not None else 0
                    
                    cursor.execute("""
                        INSERT INTO emails (`Unnamed: 0`, `Email Text`, `Email_Text_RU`, `Email Type`) 
                        VALUES (?, ?, ?, ?)
                    """, (next_idx, st.session_state.user_text, st.session_state.user_text, target_correct_label))
                    
                    conn.commit()
                    conn.close()
                    
                    st.success(f"🔹 Инцидент успешно записан под номером {next_idx} как '{target_correct_label}'! Переобучаем модели...")
                    
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as db_err:
                    st.error(f"Ошибка при работе с базой данных: {db_err}")
            else:
                st.warning("Отсутствует текст для записи.")

if st.session_state.prob is not None:
    st.divider()
    st.subheader("📊 Аналитическая визуализация исследуемого сообщения")
    
    g1, g2, g3 = st.columns(3)
    
    with g1:
        st.write("**Морфологическое облако слов**")
        
        clean_user_text = " ".join([word for word in st.session_state.user_text.split() if len(word) > 2])
        
        try:
            wc = WordCloud(width=500, height=350, background_color='#1f242d', font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf').generate(clean_user_text)
        except:
            wc = WordCloud(width=500, height=350, background_color='#1f242d').generate(clean_user_text)
            
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis("off")
        st.pyplot(fig)
        plt.close()
        
    with g2:
        st.write("**Стилометрия текста (Длина слов)**")
        words = re.findall(r'[а-яА-Яa-zA-Z0-9]+', st.session_state.user_text)
        
        if len(words) > 0:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.histplot([len(w) for w in words], kde=True, color="#FF5252" if st.session_state.prob > 0.5 else "#2ecc71", ax=ax, bins=10)
            ax.set_xlabel("Длина слова (символы)", color='white')
            ax.set_ylabel("Частота", color='white')
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Недостаточно слов для стилометрического разбора.")
        
    with g3:
        st.write("**Плотность распределения классов**")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        p = st.session_state.prob
        
        ax.pie([1-p, p], labels=['Безопасно', 'Фишинг'], autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90, textprops={'color':"w"})
        st.pyplot(fig)
        plt.close()

st.sidebar.title("⚙️ Панель управления")

if st.session_state.history:
    st.sidebar.subheader("📜 Журнал аудита сессии:")
    for idx, item in enumerate(st.session_state.history):
        button_label = f"{len(st.session_state.history) - idx}. {item['result']} ({item['score']})"
        
        if st.sidebar.button(button_label, key=f"hist_{idx}", use_container_width=True):
            st.session_state.user_text = item['text']
            st.session_state.prob = item['score_raw']
            st.session_state.rf_prob = item.get('rf_prob', item['score_raw'])
            st.session_state.gb_prob = item.get('gb_prob', item['score_raw'])
            st.rerun()
            
        st.sidebar.caption(f"{item['text'][:45]}...")
        st.sidebar.divider()
else:
    st.sidebar.write("Журнал аудита пуст.")

st.sidebar.markdown("---")
show_dashboard = st.sidebar.checkbox("📈 Активировать глобальный дэшборд БД", value=True)

if show_dashboard:
    st.markdown("---")
    st.header("📈 Глобальный анализ текущего состояния базы данных")
    
    try:
        conn = sqlite3.connect(DB_PATH)
        df_stats = pd.read_sql('SELECT `Email Text`, `Email_Text_RU`, `Email Type` FROM emails', conn)
        conn.close()
        
        df_stats = df_stats.dropna(subset=['Email_Text_RU'])
        df_stats['Email_Text_RU'] = df_stats['Email_Text_RU'].astype(str).str.strip()
        df_stats = df_stats[
            (df_stats['Email_Text_RU'].str.len() > 5) & 
            (~df_stats['Email_Text_RU'].str.startswith('[Переведено]')) &
            (df_stats['Email_Text_RU'].str.lower() != 'none')
        ]
        
        col_g1, col_g2 = st.columns(2)
        
        with col_g1:
            st.subheader("Баланс классов сообщений в системе")
            
            if len(df_stats) > 0:
                fig_pie, ax_pie = plt.subplots(figsize=(6, 4.5))
                class_counts = df_stats['Email Type'].value_counts()
                
                ax_pie.pie(
                    class_counts, 
                    labels=class_counts.index, 
                    autopct='%1.1f%%', 
                    colors=['#4CAF50', '#FF5252'], 
                    startangle=140, 
                    shadow=False,
                    textprops={'color':"w"}
                )
                st.pyplot(fig_pie)
                plt.close()
                st.write(f"📊 **Верифицировано чистых русскоязычных векторов:** `{len(df_stats)}` строк.")
            else:
                st.info("Ожидание наполнения базы верифицированными русскими переводами.")

        with col_g2:
            st.subheader("Стилометрический маркер: Длина писем")
            
            if len(df_stats) > 0:
                df_stats['text_len'] = df_stats['Email_Text_RU'].apply(len)
                fig_hist, ax_hist = plt.subplots(figsize=(6, 4.5))
                
                sns.kdeplot(data=df_stats, x='text_len', hue='Email Type', fill=True, palette='coolwarm', ax=ax_hist)
                ax_hist.set_xlim(0, df_stats['text_len'].quantile(0.95))
                ax_hist.set_xlabel("Длина строки (кол-во символов)", color='white')
                ax_hist.set_ylabel("Плотность", color='white')
                
                st.pyplot(fig_hist)
                plt.close()
            else:
                st.info("График распределения длин будет построен автоматически после очистки фейковых строк.")

        st.markdown("---")
        st.subheader("🛸 Лингвистическая карта: Облако слов во всех зафиксированных фишинг-атаках")
        
        if len(df_stats) > 0:
            df_phish = df_stats[df_stats['Email Type'] == 'Phishing Email']
            raw_text = " ".join(df_phish['Email_Text_RU'].astype(str))
            
            clean_text = re.sub(r'[^а-яА-Я\s]', '', raw_text)
            clean_text = " ".join([word for word in clean_text.split() if len(word) > 3])
            
            if len(clean_text) > 20:
                try:
                    wordcloud = WordCloud(
                        width=1200, height=450, 
                        background_color='#0e1117', 
                        colormap='Reds', 
                        max_words=70,
                        font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
                    ).generate(clean_text)
                except:
                    wordcloud = WordCloud(width=1200, height=450, background_color='#0e1117', colormap='Reds', max_words=70).generate(clean_text)
                
                fig_wc, ax_wc = plt.subplots(figsize=(15, 5))
                ax_wc.imshow(wordcloud, interpolation='bilinear')
                ax_wc.axis("off")
                st.pyplot(fig_wc)
                plt.close()
            else:
                st.warning("Недостаточно уникальных слов для генерации лингвистической карты.")
        else:
            st.warning("Облако слов сформируется после того, как переводчик запишет реальные русские тексты.")

    except Exception as dashboard_error:
        st.error(f"Внутреннее предупреждение компонента визуализации базы данных: {dashboard_error}")

st.sidebar.markdown("---")
st.sidebar.caption("Научно-исследовательский дипломный проект. Разработка ИИ-систем предотвращения угроз ИБ на базе мультимодельного ансамбля (Random Forest & Gradient Boosting).")