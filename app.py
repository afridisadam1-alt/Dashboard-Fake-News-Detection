# =========================================================
# app.py – Disinformation Detection Dashboard (DL + ML Cached, Toolbar Hidden)
# =========================================================

import os, warnings, pickle, re
import streamlit as st
st.set_page_config(page_title="Disinformation Detection Dashboard", layout="wide")
import pandas as pd
import numpy as np
from pathlib import Path
from PyPDF2 import PdfReader
from docx import Document
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import altair as alt
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import tensorflow as tf
import hashlib
def set_active_source(source, text):
    st.session_state.active_source = source
    st.session_state.input_text = clean_text(text)
    st.session_state.text_hash = None
    st.session_state.summary = None
    st.session_state.current_label = None
    st.session_state.top_keywords = ""
    st.session_state.prediction_done = False
if "text_hash" not in st.session_state:
    st.session_state.text_hash = None


def get_hash(text):
    return hashlib.md5(text.encode()).hexdigest()
# =========================
# SESSION STATE INIT (CLEAN)
# =========================
defaults = {
    "top_keywords": "",
    "summary": None,
    "input_text": "",
    "prediction_done": False,
    "input_source": "dataset",
    "active_source": "dataset",
    "current_label": None,
    "last_zip_file": None,
     "zip_initialized": False,
    "zip_user_selected": False,
    "questionnaire_submitted": False
}

for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

#Gemini API
import google.generativeai as genai
def set_source(source):
    st.session_state.input_source = source
    st.session_state.active_source = source   # 🔥 IMPORTANT FIX
    st.session_state.input_text = ""
    st.session_state.prediction_done = False
    st.session_state.summary = None
    st.session_state.current_label = None

try:
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    gemini_model = genai.GenerativeModel("models/gemini-2.5-flash")
except Exception:
    st.error("Gemini API not available. Please check API key.")
    gemini_model = None
# =========================================================
# SYSTEM INTRO (HERO SECTION)
# =========================================================
st.markdown("""
<style>
.hero-panel { background: linear-gradient(120deg,#1E3A5F,#244E7B); padding: clamp(20px,4vw,40px); border-radius: 16px; margin-bottom: 24px; box-shadow: 0 4px 14px #1e3a5f18; }
.big-title { font-size: clamp(24px,3vw,36px); font-weight: 800; color: #fff; text-align:center; margin-bottom:12px; }
.sub-text { font-size:16px; color:#F1F5F9; text-align:center; line-height:1.65; max-width:900px; margin:0 auto 18px; }
.author-box { font-size:14px; color:#DBEAFE; text-align:center; line-height:1.6; }
[data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 2rem; }
[data-testid="stSidebar"] { border-right:1px solid #CBD5E1; }
[data-testid="stForm"] { background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:clamp(12px,2vw,24px); }
[data-testid="stExpander"] summary { font-weight:700; }
[data-testid="stProgress"] [role="progressbar"] > div { transition:width .25s ease; }
.stButton button, .stFormSubmitButton button { border-radius:9px; transition:background-color .18s ease,box-shadow .18s ease,transform .18s ease; }
.stButton button:not(:disabled):hover, .stFormSubmitButton button:not(:disabled):hover { box-shadow:0 3px 10px #1e3a5f22; transform:translateY(-1px); }
.stButton button:focus-visible, .stFormSubmitButton button:focus-visible { outline:3px solid #2563EB; outline-offset:3px; }
.st-key-nav_dataset button,.st-key-nav_zip button,.st-key-nav_upload button { min-height:64px; white-space:normal; }
.analysis-result { animation: result-in .25s ease-out both; }
@keyframes result-in { from {opacity:0; transform:translateY(5px);} to {opacity:1; transform:translateY(0);} }
@media(prefers-reduced-motion:reduce) { .analysis-result {animation:none;} .stButton button,.stFormSubmitButton button,[data-testid="stProgress"] * {transition:none!important; transform:none!important;} }
</style>

<div class="hero-panel">
<div class="big-title">
🧠 AI-Based Disinformation Detection System
</div>

<div class="sub-text">
A research platform using a Passive Aggressive machine learning classifier to analyse news as <b>True</b> or <b>Disinformation</b>, with keyword visualisations and AI-generated explanations.
</div>

<div class="author-box">
<b>Developed by:</b> Mr Sadam Hussain (PhD Scholar) | Disinformation Detection & AI Systems<br>
<b>Purpose:</b> Academic research on fake news detection, user trust, and human-AI interaction
</div>
</div>
            
""", unsafe_allow_html=True)


# =========================================================
# Check package versions
# =========================================================
print("streamlit:", st.__version__)
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
print("python-docx:", Document.__module__.split('.')[0], "version not directly accessible")
print("tensorflow:", tf.__version__)
print("altair:", alt.__version__)
print("wordcloud:", WordCloud.__module__.split('.')[0], "version not directly accessible")

# =========================================================
# System cleanup
# =========================================================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

# =========================================================
# Constants
# =========================================================
MAX_LEN = 700

# =========================================================
# Text cleaning function
# =========================================================
def clean_text(text):
    """
    Removes special/garbled characters and extra whitespace
    """
    text = re.sub(r"[^\x00-\x7F]+", " ", text)  # remove non-ASCII
    text = re.sub(r"\s+", " ", text)            # collapse multiple spaces
    return text.strip()

# =========================================================
# Dataset configs (local files only)
# =========================================================
ml_datasets = {
"EUvsIGF": {"model": "euvsipf_pac.pkl", "vectorizer": "euvsipf_vectorizer.pkl", "csv": "EUvsIPF-Dataset_sample20.csv", "text_col": "text_english"},
}

dl_datasets = {

    "EUvsIGF": {"model": "EUvsIPF_bilstm.h5", "tokenizer": "EUvsIPF_tokenizer.pkl", "csv": "EUvsIPF-Dataset_sample20.csv", "text_col": "text_english"},
}

# =========================================================
# Prediction label mapping
# =========================================================
PRED_LABEL_MAP = {
    "FA-KES": {0: "TRUE", 1: "Fake"},
    "ISOT": {0: "True", 1: "Fake"},
    "EUvsISOT": {0: "True", 1: "disinformation"},
    "George McIntire": {0: "REAL", 1: "FAKE"},
    "EUvsIGF": {0: "true", 1: "disinformation"},
    "EUvsDisinfo": {0: "support", 1: "disinformation"},
}

DL_POSITIVE_LABEL = {
    "FA-KES": PRED_LABEL_MAP["FA-KES"],
    "ISOT": PRED_LABEL_MAP["ISOT"],
    "EUvsISOT": PRED_LABEL_MAP["EUvsISOT"],
}

# =========================================================
# Label normalization
# =========================================================
def normalize_prediction(dataset_name, pred_label):
    map_ = PRED_LABEL_MAP.get(dataset_name, {})
    if isinstance(pred_label, str) and pred_label.isdigit():
        pred_label = int(pred_label)
    mapped = map_.get(pred_label, pred_label)
    mapped_lower = str(mapped).strip().lower()
    if mapped_lower in ["true", "real", "support", "0"]:
        return "True"
    elif mapped_lower in ["fake", "1"]:
        return "Fake"
    elif mapped_lower in ["disinformation"]:
        return "Disinformation"
    return str(mapped)

# =========================================================
# Detect label column
# =========================================================
def detect_label_column(df, dataset_name):
    if dataset_name == "FA-KES": return "labels"
    elif dataset_name == "ISOT": return "label"
    elif dataset_name == "EUvsISOT": return "class"
    else:
        for col in ["class", "label", "labels"]:
            if col in df.columns: return col
    return None

# =========================================================
# Load dataset (local only)
# =========================================================
@st.cache_data(show_spinner=False)
def load_dataset(cfg, dataset_name):
    csv_file = cfg["csv"]
    df = pd.read_csv(csv_file)
    label_col = detect_label_column(df, dataset_name)
    text_col = cfg["text_col"]
    df[label_col] = pd.Series(df[label_col], dtype=str).str.strip()
    df[text_col] = pd.Series(df[text_col], dtype=str).str.strip()
    df[text_col] = df[text_col].apply(clean_text)  # <-- clean dataset text
    df = df[~df[label_col].isin(["", "nan", "NaN"])]
    df = df[df[text_col] != ""]
    title_col = next((c for c in ["title_english", "title", "article_title", "headline"] if c in df.columns), None)
    df = df[[text_col, label_col] + ([title_col] if title_col else [])].copy()
    df["Select"] = False
    return df, label_col

# =========================================================
# Load ML model (local only)
# =========================================================
@st.cache_resource
def load_ml_model(model_file, vector_file, dataset_name):
    with open(model_file, "rb") as f: model = pickle.load(f)
    with open(vector_file, "rb") as f: vec = pickle.load(f)
    return model, vec

# =========================================================
# Load DL model (local only)
# =========================================================
@st.cache_resource
def load_dl_model(model_file, tokenizer_file, dataset_name):
    model = load_model(model_file, compile=False)
    with open(tokenizer_file, "rb") as f: tok = pickle.load(f)
    return model, tok

# =========================================================
# Hide download button / toolbar
# =========================================================
st.markdown("""
    <style>
        [data-testid="stElementToolbar"] {display: none !important;}
        [data-testid="stDataFrameToolbar"] {display: none !important;}
    </style>
""", unsafe_allow_html=True)

# =========================================================
# Sidebar – model selection
# =========================================================
#st.sidebar.title("Model Selection")
model_type = "ML (Passive Aggressive Classifier)"
st.sidebar.title("Research Dashboard")
st.sidebar.caption("Classification model")
st.sidebar.markdown("**Passive Aggressive Classifier**")
st.sidebar.caption("Binary news classification")
st.sidebar.divider()
st.sidebar.markdown("**Testing tasks**")
if model_type == "ML (Passive Aggressive Classifier)":
    dataset = list(ml_datasets.keys())[0]
    cfg = ml_datasets[dataset]
    model, vectorizer = load_ml_model(cfg["model"], cfg["vectorizer"], dataset)
    is_ml = True
else:
    dataset = list(dl_datasets.keys())[0]
    cfg = dl_datasets[dataset]
    model, tokenizer = load_dl_model(cfg["model"], cfg["tokenizer"], dataset)
    is_ml = False

df, label_col = load_dataset(cfg, dataset)
text_col = cfg["text_col"]

# =========================================================
# Prediction function
# =========================================================
def predict(text):
    clean = clean_text(text)  # <-- clean input text
    if is_ml:
        pred = model.predict(vectorizer.transform([clean.lower()]))[0]
        return normalize_prediction(dataset, pred)
    else:
        seq = tokenizer.texts_to_sequences([clean])
        X = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
        pred_prob = float(model.predict(X, verbose=0)[0][0])
        pred_class = 1 if pred_prob > 0.5 else 0
        label_map = DL_POSITIVE_LABEL.get(dataset, PRED_LABEL_MAP.get(dataset, {}))
        return label_map.get(pred_class, "Disinformation" if pred_class==1 else "True")



# =========================================================
# Text search / filter
# =========================================================
# Participant task navigation (only the active task executes).
TASKS = {"dataset": "Task 1 · Existing dataset", "zip": "Task 2 · Unseen dataset", "upload": "Task 3 · Your own article"}
if "completed_tasks" not in st.session_state:
    st.session_state.completed_tasks = set()
if "participant_task" not in st.session_state:
    st.session_state.participant_task = "dataset"

def choose_task(task):
    st.session_state.participant_task = task

st.markdown("**Participant testing progress**")
st.progress(len(st.session_state.completed_tasks) / 3)
st.caption(f"{len(st.session_state.completed_tasks)} of 3 tasks completed")
nav_cols = st.columns(3)
for col, (task, title) in zip(nav_cols, TASKS.items()):
    done = task in st.session_state.completed_tasks
    col.button(("✓ " if done else "") + title, key="nav_" + task,
               type="primary" if st.session_state.participant_task == task else "secondary",
               use_container_width=True, on_click=choose_task, args=(task,))
    st.sidebar.write(("✓ " if done else "○ ") + title)
active_task = st.session_state.participant_task
st.divider()
selected_text = ""

if active_task == "dataset":
    st.subheader("Task 1: Analyse News from the Existing Dataset")
    st.caption("Choose a news article from the existing collection.")
    df_f = df[df[label_col].notna()].copy()
    col1, col2 = st.columns([3, 2])
    with col1:
        with st.form("search_form", border=False):
            search_query = st.text_input("Search news articles:", placeholder="Type a keyword or phrase...", max_chars=100)
            st.form_submit_button("Search")
    if search_query:
        df_f = df_f[df_f[text_col].astype(str).str.contains(search_query, case=False, na=False, regex=False)]
    if df_f.empty:
        st.warning("No matching news articles found.")
    else:
        df_view = df_f.groupby(label_col, group_keys=False).head(5).head(10).copy()
        title_col = next((c for c in ["title_english", "title", "article_title", "headline"] if c in df_view.columns), None)
        def article_caption(i):
            if (
                title_col
                and pd.notna(df_view.loc[i, title_col])
                and str(df_view.loc[i, title_col]).strip()
            ):
                return clean_text(str(df_view.loc[i, title_col]))

            return str(df_view.loc[i, text_col])[:120] + (
        "..." if len(str(df_view.loc[i, text_col])) > 120 else ""
    )
        selected_index = st.radio("Choose a news article:", df_view.index.tolist(),
                                  index=None, format_func=article_caption,
                                  key="dataset_radio_" + get_hash(str(search_query)))
        if selected_index is not None:
            selected_text = clean_text(df_view.loc[selected_index, text_col])

elif active_task == "zip":
    st.subheader("Task 2: Analyse News from an Unseen Dataset")
    st.caption("Choose a topic first, then select a news article.")
    import zipfile
    import io
    ZIP_PATH = "news_data.zip"
    try:
        with zipfile.ZipFile(ZIP_PATH) as zip_data:
            topic_folders = {
                "Election interference": "Election interference",
                "Russa Ukrain Conflict": "Russia–Ukraine conflict",
                "Syria War": "Syrian war",
                "Covid-19": "COVID-19",
                "GeoPoliticalConflicts": "Geopolitical conflicts",
            }
            articles_by_topic = {topic: [] for topic in topic_folders.values()}
            for f in zip_data.namelist():
                parts = f.split("/")
                if (len(parts) != 4 or parts[0] != "news_data"
                    or any(part.startswith((".", "~$")) for part in parts)
                    or not f.lower().endswith((".txt", ".pdf", ".docx", ".csv"))):
                    continue
                folder = parts[2]
                prefix = {"True Contents": "True", "Disinformation Contents": "Disinfo"}.get(parts[1])
                if prefix and folder.startswith(prefix):
                    topic = topic_folders.get(folder[len(prefix):])
                    if topic:
                        articles_by_topic[topic].append(f)

            # Deterministic mixed ordering; never expose ground-truth filenames.
            for files in articles_by_topic.values():
                files.sort(key=get_hash)
            selected_topic = st.selectbox(
                "Choose a news topic:", list(articles_by_topic), index=None,
                key="zip_topic", placeholder="Select a topic"
            )
            selected_display = None
            if selected_topic is not None:
                files = articles_by_topic[selected_topic]
                st.caption(f"{len(files)} news articles available")
                display_files = {f"Article {i:02d}": f for i, f in enumerate(files, 1)}
                if st.session_state.get("zip_previous_topic") != selected_topic:
                    st.session_state.pop("zip_topic_article", None)
                st.session_state.zip_previous_topic = selected_topic
                selected_display = st.selectbox(
                    "Choose a news article:", list(display_files), index=None,
                    key="zip_topic_article", placeholder="Select a news article"
                )
            else:
                st.session_state.pop("zip_topic_article", None)
                st.session_state.zip_previous_topic = None
            if selected_display is not None:
                selected_file = display_files[selected_display]
                file_bytes = zip_data.read(selected_file)
                ext = selected_file.split(".")[-1].lower()

                text = ""

                if ext == "txt":
                    text = file_bytes.decode("utf-8", errors="ignore")

                elif ext == "pdf":
                    reader = PdfReader(io.BytesIO(file_bytes))
                    text = "\n".join(
                        p.extract_text() or ""
                        for p in reader.pages
                    )

                elif ext == "docx":
                    doc = Document(io.BytesIO(file_bytes))
                    text = "\n".join(
                        p.text for p in doc.paragraphs
                    )

                elif ext == "csv":
                    text = file_bytes.decode(
                        "utf-8",
                        errors="ignore"
                    )

                selected_text = clean_text(text)
                if selected_text:
                    st.success(f"Loaded: {selected_display}")
                else:
                    st.warning("No readable text found")
    except Exception as e:
        st.error(f"Unable to read the news collection: {e}")

else:
    st.subheader("Task 3: Analyse Your Own News Article")
    st.caption("Upload a news article from an approved public news source. Do not upload personal or confidential documents.")
    uploaded_file = st.file_uploader("Upload TXT, PDF, DOCX, or CSV", type=["txt", "pdf", "docx", "csv"], key="participant_upload")
    if uploaded_file is not None:
        file_name = uploaded_file.name.lower()
        text = ""
        uploaded_file.seek(0)

        try:
            # TXT
            if file_name.endswith(".txt"):
                text = uploaded_file.read().decode(
                    "utf-8",
                    errors="ignore"
                )

            # PDF
            elif file_name.endswith(".pdf"):
                reader = PdfReader(uploaded_file)
                text = "\n".join(
                    page.extract_text() or ""
                    for page in reader.pages
                )

            # DOCX
            elif file_name.endswith(".docx"):
                doc = Document(uploaded_file)
                text = "\n".join(
                    para.text for para in doc.paragraphs
                )

            # CSV
            elif file_name.endswith(".csv"):
                uploaded_df = pd.read_csv(uploaded_file)

                possible_cols = [
                    "text",
                    "content",
                    "article",
                    "news",
                    "text_english"
                ]

                found_col = None

                for col in possible_cols:
                    if col in uploaded_df.columns:
                        found_col = col
                        break

                if found_col:
                    text = " ".join(
                        uploaded_df[found_col]
                        .astype(str)
                        .tolist()
                    )
                else:
                    st.error("No valid text column found in CSV")

            text = clean_text(text)

            if text.strip():
                selected_text = text
                st.success(
                    f"Uploaded file loaded: {uploaded_file.name}"
                )
            
         
            else:
                st.warning("No readable text found")

        except Exception as e:
            st.error(f"Error reading uploaded file: {e}")

# Reset stale results only when the active source or selected text changes.
if (st.session_state.active_source != active_task or st.session_state.input_text != selected_text):
    set_active_source(active_task, selected_text)
    st.session_state.input_source = active_task

#AI summary function
# =========================================================
# AI summary function (FIXED)
# =========================================================
@st.cache_data(show_spinner=False)
def generate_summary(keywords, label):
    if not keywords:
        return "No significant keywords were extracted."

    try:
        keyword_list = [k.strip() for k in keywords.split(",") if k.strip()]
        top_keywords = " ".join(keyword_list[:5])

        prompt = f"""
Keywords:
{top_keywords}

Label:
{label}
Display the label also with predected label {label}
Explain briefly in under 60 words.
"""

        # 🔥 SAFE GUARD
        response = gemini_model.generate_content(prompt)

        if response and hasattr(response, "text"):
            return response.text.strip()

        return "No response from AI model."

    except Exception as e:
        return f"AI error: {str(e)}"
# =========================================================
# Dynamic color Predict button
# =========================================================
button_color = "#4CAF50"  # default green
button_placeholder = st.empty()


## =========================================================
# Predict Button
# =========================================================
# =========================================================
# DISPLAY SELECTED / UPLOADED TEXT
# =========================================================
st.subheader("📝 Selected News Article")

if st.session_state.input_text.strip() != "":

    st.text_area(
        "Review the selected news article:",
        value=st.session_state.input_text,
        height=250,
        disabled=True
    )

else:

    st.info(
        "Choose or upload a news article in the active task."
    )
# =========================================================
# Predict Button
# =========================================================




st.markdown("""
<style>
.st-key-predict_btn button:not(:disabled) {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.5rem 1.5rem;
    transition: all 0.2s ease;
}

.st-key-predict_btn button:not(:disabled):hover {
    background-color: #1E40AF;
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 6px 14px rgba(79, 70, 229, 0.35);
}

.st-key-predict_btn button:active {
    transform: translateY(0);
    box-shadow: none;
}
</style>
""", unsafe_allow_html=True)

analyse_clicked = st.button("Analyse News Article", key="predict_btn", disabled=not bool(st.session_state.input_text.strip()))
if analyse_clicked or st.session_state.prediction_done:
    current_text = clean_text(st.session_state.input_text)
    current_source = st.session_state.active_source

      # 🔥 ensure fresh input
    if st.session_state.text_hash != get_hash(current_text):
        st.session_state.text_hash = get_hash(current_text)

    if current_text == "":
        st.warning("Please select or upload text first.")
    else:
        if analyse_clicked:
            with st.spinner("Analysing news article..."):
                st.session_state.current_label = predict(current_text)
        label = st.session_state.current_label

        # ============================
        # SHOW RESULT IMMEDIATELY
        # ============================
        label_color = (
            "#B91C1C"
            if label.lower() in ["fake", "disinformation"]
            else "#15803D"
        )

        label_icon = (
            "🚨"
            if label.lower() in ["fake", "disinformation"]
            else "✅"
        )

        st.markdown(f"""
        <div class="analysis-result" style="
            background-color: {label_color};
            padding: 18px;
            border-radius: 12px;
            text-align: center;
            font-size: 28px;
            font-weight: bold;
            color: white;
            margin-top: 15px;
        ">
            {label_icon} Model classification: {label.upper()}
        </div>
        """, unsafe_allow_html=True)

        # ============================
        # VISUALIZATION
        # ============================
        st.subheader("📊 Important Keywords")

        if is_ml:

            X = vectorizer.transform([current_text.lower()])
            names = vectorizer.get_feature_names_out()

            if X.nnz > 0:

                df_plot = pd.DataFrame({
                    "Word": names[X.indices],
                    "Importance": X.data
                }).sort_values(
                    "Importance",
                    ascending=False
                ).head(20)

                chart = alt.Chart(df_plot).mark_bar(color="#2563EB").encode(
                    x="Importance",
                    y=alt.Y("Word", sort='-x')
                )

                st.altair_chart(
                    chart,
                    use_container_width=True
                )

                st.session_state.top_keywords = ", ".join(
                    df_plot["Word"].tolist()
                )

            else:
                st.info("No important keywords found.")
                st.session_state.top_keywords = ""

        else:

            wc = WordCloud(
                width=800,
                height=400,
                background_color="white",
                max_words=20
            ).generate(current_text)

            fig, ax = plt.subplots()

            ax.imshow(wc)

            ax.axis("off")

            st.pyplot(fig)

            plt.close(fig)

            st.session_state.top_keywords = ", ".join(
                list(wc.words_.keys())[:20]
            )

        # ============================
        # AI EXPLANATION LAST
        # ============================
        st.subheader("🧠 AI Explanation")

        with st.spinner("Generating explanation..."):

            summary = generate_summary(
                st.session_state.top_keywords,
                label
            )

            st.session_state.summary = summary

        st.write(st.session_state.summary)
        st.caption("This model classification is not independent verification of factual accuracy. The keyword chart shows TF-IDF weights for the ML model, not causal feature contributions.")
        if analyse_clicked:
            st.session_state.prediction_done = True
            if active_task not in st.session_state.completed_tasks:
                st.session_state.completed_tasks.add(active_task)
                st.rerun()
st.sidebar.divider()
st.sidebar.caption("Academic research · Disinformation detection and explainable AI")
import gspread
from google.oauth2.service_account import Credentials
import datetime

SHEET_ID = "1UklQD2URWeB9l6X4hTnDc9YRcNJA0d7BeOx7wXTz280"
WORKSHEET_NAME = "X_Feedback_Dashboard"

@st.cache_resource
def connect_gsheet():

    creds_dict = dict(st.secrets["gcp_service_account"])

    creds = Credentials.from_service_account_info(
        creds_dict,
        scopes=[
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive"
        ]
    )

    client = gspread.authorize(creds)

    spreadsheet = client.open_by_key(SHEET_ID)

    return spreadsheet.worksheet(WORKSHEET_NAME)

try:
    sheet = connect_gsheet()

except Exception as e:
    sheet = None
    st.error(f"Google Sheet connection failed: {e}")

# =========================================================
st.markdown("---")
st.header("🧠 Post-Analysis Questionnaire")
if len(st.session_state.completed_tasks) < 3:
    st.info("Please complete all three testing tasks before proceeding to the questionnaire. You may discontinue participation at any time.")
else:
    st.subheader("System Evaluation (Likert Scale)")

    if "questionnaire_submitted" not in st.session_state:
        st.session_state.questionnaire_submitted = False

    with st.form("feedback_form"):

        st.subheader("Participant Profile")
        left, right = st.columns(2)
        with left:
            age = st.selectbox('Age Group', ['18–24', '25–34', '35–44', '45–54', '55+'], index=None, placeholder='Select an option')
            education = st.selectbox('Education Level', ['High School', 'Undergraduate', 'Postgraduate', 'PhD', 'Other'], index=None, placeholder='Select an option')
            ai_level = st.selectbox('AI Knowledge', ['None', 'Basic', 'Intermediate', 'Advanced'], index=None, placeholder='Select an option')
        with right:
            gender = st.selectbox('Gender', ['Male', 'Female', 'Other', 'Prefer not to say'], index=None, placeholder='Select an option')
            field = st.selectbox('Field of Study', ['AI/CS', 'Social Sciences', 'Journalism', 'Business', 'Other'], index=None, placeholder='Select an option')
            news_freq = st.selectbox('News Consumption Frequency', ['Rarely', 'Weekly', 'Daily', 'Multiple times/day'], index=None, placeholder='Select an option')

        st.subheader("System Evaluation (1–5)")

        st.markdown("""
    **1 = Strongly Disagree**  
    **2 = Disagree**  
    **3 = Neutral**  
    **4 = Agree**  
    **5 = Strongly Agree**
    """)

        # -------------------------------
        # SUS-Inspired Usability Questions
        # -------------------------------
        st.markdown("### Usability (SUS-Inspired)")
        scale_hint = "(1 = Strongly Disagree → 5 = Strongly Agree)"

        q1 = st.radio(
            f"I think that I would like to use this system frequently {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q1"
        )

        q2 = st.radio(
            f"I found the system unnecessarily complex {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q2"
        )

        q3 = st.radio(
            f"I thought the system was easy to use {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q3"
        )

        q4 = st.radio(
            f"I think that I would need the support of a technical person to use this system {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q4"
        )

        q5 = st.radio(
            f"I found the various functions in this system were well integrated {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q5"
        )

        q6 = st.radio(
            f"I thought there was too much inconsistency in this system {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q6"
        )
        q7 = st.radio(
            f"I would imagine that most people would learn to use this system very quickly {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q7"
        )

        q8 = st.radio(
            f"I found the system very cumbersome (Difficult) to use {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q8"
        )
        q9 = st.radio(
            f"I felt very confident using the system {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q9"
        )
        q10 = st.radio(
            f"I needed to learn a lot of things before I could get going with this system {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q10"
        )

        # -------------------------------
        # Explainability
        # -------------------------------
        st.markdown("### Explainability")

        q11 = st.radio(
            f"The model predictions were clearly presented {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q11"
        )

        q12 = st.radio(
            f"The visualisations and summary helped me understand the prediction results {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q12"
        )
        # -------------------------------
        # Trust
        # -------------------------------
        st.markdown("### Trust")

        q13 = st.radio(
            f"I trust the system’s predictions {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q13"
        )

        # -------------------------------
        # Usefulness
        # -------------------------------
        st.markdown("### Usefulness")

        q14 = st.radio(
            f"This system is useful for identifying fake news/disinformation {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q14"
        )

        q15 = st.radio(
            f"The dashboard helped me make better decisions about whether news content was trustworthy {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q15"
        )

        # -------------------------------
        # Adoption
        # -------------------------------
        st.markdown("### Future Adoption")

        q16 = st.radio(
            f"I would use this system again in the future {scale_hint}.",
            options=[1, 2, 3, 4, 5], index=None, horizontal=True, key="q16"
        )

        comments = st.text_area(
            "What improvements would you suggest for this dashboard?"
        )

        submit = st.form_submit_button("Submit Feedback")

    # =========================================================
    # SAVE TO GOOGLE SHEETS
    # =========================================================
    if submit and any(value is None for value in [age, gender, education, field, ai_level, news_freq, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, q16]):
        st.warning("Please select a response for each profile and rating question before submitting. Additional feedback is optional.")
    elif submit:

        try:
            if sheet is not None:
                sheet.append_row([
                    str(datetime.datetime.now()),
                    model_type,
                    dataset,
                    age,
                    gender,
                    education,
                    field,
                    ai_level,
                    news_freq,

                    # SUS-inspired usability
                    q1,  # FrequentUse
                    q2,  # Complex
                    q3,  # EasyUse
                    q4,  # TechSupport
                    q5,  # WellIntegrated
                    q6,  # Inconsistency
                    q7,  # QuickLearning
                    q8,  # Cumbersome (Difficult)
                    q9,  # Confidence
                    q10,  # LearnBeforeUse

                    # Explainability
                    q11,  # Prediction_Clarity
                    q12,  # Visualization_Helpfulness

                    # Trust
                    q13,  # Trust

                    # Usefulness
                    q14,  # Usefulness
                    q15, # Decision_Support

                    # Adoption
                    q16, # Reuse_Intention

                    comments
                ])

                st.success("✅ Feedback saved")

            else:
                st.warning("⚠ Google Sheet not connected. Data not saved.")

            st.session_state.questionnaire_submitted = True

        except Exception as e:
            st.error(f"Error saving feedback: {e}")

st.divider()
st.caption("Academic research prototype · Disinformation Detection & AI Systems")
