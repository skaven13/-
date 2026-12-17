import streamlit as st
import spacy
# Запуск в терминале: streamlit run zadanie.py

@st.cache_resource
def load_nlp():
    return spacy.load("ru_core_news_md")


nlp = load_nlp()

IMPORTANT_WORDS = {"стоить", "стоит", "сколько", "когда", "где", "как", "не"}
for word in IMPORTANT_WORDS:
    nlp.Defaults.stop_words.discard(word)
    nlp.vocab[word].is_stop = False

FAQ = {
    "привет здравствуй добрый день": "Привет! Чем я могу помочь?",
    "график режим часы работы когда открыто": "Мы работаем ежедневно с 9:00 до 21:00 без выходных.",
    "цена стоимость сколько стоит услуги": "Базовый тариф стоит 1000 рублей в месяц. Подробности в разделе прайс-листа.",
    "контакты телефон адрес как связаться где находитесь": "Наш телефон: +7991234567. Мы находимся , г. Зеленоград, пр-кт Панфиловский, д. 8, стр. 6.",
    "доставка курьер сроки привезти": "Доставка занимает от 1 до 3 рабочих дней и бесплатна при заказе от 3000 рублей.",
}
SIMILARITY_THRESHOLD = 0.55

def clean_text(text):
    doc = nlp(text.lower())
    lemmas = []
    for token in doc:
        if not token.is_stop and not token.is_punct:
            lemmas.append(token.lemma_)
    return " ".join(lemmas)

faq_docs = []
for question, answer in FAQ.items():
    cleaned_question = clean_text(question)
    if not cleaned_question:
        cleaned_question = question.lower()
    faq_docs.append((nlp(cleaned_question), answer))

def get_bot_response(user_input):
    cleaned_input = clean_text(user_input)
    if cleaned_input:
        user_doc = nlp(cleaned_input)
    else:
        user_doc = nlp(user_input.lower())
    if user_doc.vector_norm == 0:
        return (
            "Извините, я не совсем понял запрос. Попробуйте переформулировать."
        )

    best_score = 0.0
    best_answer = None

    for faq_doc, answer in faq_docs:
        score = user_doc.similarity(faq_doc)
        if score > best_score:
            best_score = score
            best_answer = answer

    if best_answer is None or best_score < SIMILARITY_THRESHOLD:
        return "К сожалению, я пока не знаю ответа на этот вопрос. Спросите про график работы, цены, доставку или контакты."

    return best_answer

st.set_page_config(page_title="Чат-бот", page_icon="🤖")
st.title("Простой чат-бот")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Здравствуйте! Спросите меня о ценах, доставке или часах работы.",
        }
    ]

QUICK_QUESTIONS = [
    "Какой у вас график работы?",
    "Сколько стоит?",
    "Где вы находитесь?",
    "Сколько идёт доставка?",
]

clicked_question = None
cols = st.columns(len(QUICK_QUESTIONS))
for i in range(len(QUICK_QUESTIONS)):
    question_text = QUICK_QUESTIONS[i]
    if cols[i].button(question_text):
        clicked_question = question_text

typed_question = st.chat_input("Напишите ваш вопрос...")

prompt = None
if clicked_question is not None:
    prompt = clicked_question
elif typed_question is not None:
    prompt = typed_question

if prompt is not None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    response = get_bot_response(prompt)
    st.session_state.messages.append({"role": "assistant", "content": response})

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
