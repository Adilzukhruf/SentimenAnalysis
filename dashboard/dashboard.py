import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from pathlib import Path

# ====== Konfigurasi ======
CSV_PATH = "data/final_dataset.csv"  # ubah path jika perlu

st.set_page_config(layout="wide", page_title="Sentiment Analysis Dashboard")

# ====== Helper ======
@st.cache_data
def load_data(path=CSV_PATH):
    df = pd.read_csv(path)
    # coba konversi kolom tanggal bila ada
    for c in df.columns:
        if 'date' in c.lower() or 'time' in c.lower():
            try:
                df[c] = pd.to_datetime(df[c])
            except Exception:
                pass
    return df

def generate_wordcloud(text_series, max_words=100):
    text = " ".join(str(t) for t in text_series.dropna().astype(str))
    if not text.strip():
        return None
    wc = WordCloud(width=800, height=400, background_color='white', max_words=max_words)
    wc.generate(text)
    return wc

def df_to_download_link(df, filename="filtered_dataset.csv"):
    csv = df.to_csv(index=False).encode('utf-8')
    b64 = base64.b64encode(csv).decode('utf-8')
    return f"data:file/csv;base64,{b64}"

# ====== Load data ======
st.title("Dashboard Sentimen")
st.markdown("Aplikasi visualisasi dataset sentiment. Gunakan sidebar untuk memfilter data.")

try:
    df = load_data()
except FileNotFoundError:
    st.error(f"File CSV tidak ditemukan di {CSV_PATH}. Ubah CSV_PATH di kode.")
    st.stop()
except Exception as e:
    st.error(f"Gagal memuat dataset: {e}")
    st.stop()

# ====== Deteksi kolom default ======
text_cols = [c for c in df.columns if df[c].dtype == object]
preferred_text_col = None
for try_col in ['clean_text', 'text', 'tweet', 'content']:
    if try_col in df.columns:
        preferred_text_col = try_col
        break
if not preferred_text_col and text_cols:
    preferred_text_col = text_cols[0]

possible_sentiment_cols = [c for c in df.columns if 'sentiment' in c.lower() or 'label' in c.lower() or c.lower() in ['target', 'y']]
possible_date_cols = [c for c in df.columns if df[c].dtype.kind in 'M' or 'date' in c.lower() or 'time' in c.lower()]

# ====== Sidebar (filters) ======
st.sidebar.header("Filter Data")
sentiment_col = st.sidebar.selectbox("Pilih kolom sentiment / label", options=(possible_sentiment_cols + [None]) if possible_sentiment_cols else ([None] + df.columns.tolist()), index=0)
text_col = st.sidebar.selectbox("Pilih kolom teks", options=([preferred_text_col] if preferred_text_col else []) + text_cols if text_cols else df.columns.tolist(), index=0 if preferred_text_col else 0)
date_col = st.sidebar.selectbox("Pilih kolom tanggal (opsional)", options=[None] + possible_date_cols, index=0)

# Tanggal range jika ada
date_range = None
if date_col:
    try:
        min_date = pd.to_datetime(df[date_col].min()).date()
        max_date = pd.to_datetime(df[date_col].max()).date()
        date_range = st.sidebar.date_input("Rentang tanggal", value=(min_date, max_date))
    except Exception:
        date_range = None

# Filter kata kunci dan panjang teks
keywords = st.sidebar.text_input("Kata kunci (pisahkan koma)")
min_len = st.sidebar.slider("Minimal panjang teks (karakter)", 0, 1000, 0)

# Confidence filter jika kolom confidence ada
confidence_col = None
for c in df.columns:
    if 'confidence' in c.lower() or 'score' in c.lower():
        confidence_col = c
        break
conf_min = None
if confidence_col:
    conf_min = st.sidebar.slider(f"Filter {confidence_col} >= ", 0.0, 1.0, 0.0, step=0.01)

# ====== Apply filters ======
filtered = df.copy()

# date filter
if date_col and date_range and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    end = end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    filtered = filtered[(pd.to_datetime(filtered[date_col]) >= start) & (pd.to_datetime(filtered[date_col]) <= end)]

# keywords
if keywords:
    kws = [k.strip().lower() for k in keywords.split(",") if k.strip()]
    if kws and text_col in filtered.columns:
        mask = pd.Series(False, index=filtered.index)
        for k in kws:
            mask = mask | filtered[text_col].fillna("").astype(str).str.lower().str.contains(k)
        filtered = filtered[mask]

# length
if min_len > 0 and text_col in filtered.columns:
    filtered = filtered[filtered[text_col].fillna("").astype(str).str.len() >= min_len]

# confidence
if conf_min is not None and confidence_col in filtered.columns:
    filtered = filtered[filtered[confidence_col].astype(float) >= conf_min]

# ====== Main layout ======
st.header("Ringkasan")
c1, c2, c3 = st.columns(3)
c1.metric("Total data (filter)", len(filtered))
if sentiment_col and sentiment_col in filtered.columns:
    c2.metric("Jumlah label unik", filtered[sentiment_col].nunique())
else:
    c2.metric("Jumlah label unik", "N/A")
c3.metric("Jumlah kolom", filtered.shape[1])

# Distribusi sentiment
st.subheader("Distribusi Sentiment")
if sentiment_col and sentiment_col in filtered.columns:
    dist = filtered[sentiment_col].value_counts().reset_index()
    dist.columns = [sentiment_col, "count"]
    fig = px.pie(dist, names=sentiment_col, values="count", title="Distribusi Sentimen")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Kolom sentiment tidak dipilih atau tidak ditemukan. Pilih kolom yang sesuai di sidebar.")

# Time series per hari
if date_col and date_col in filtered.columns and sentiment_col and sentiment_col in filtered.columns:
    st.subheader("Trend Sentiment per Hari")
    ts = filtered.copy()
    ts['__date'] = pd.to_datetime(ts[date_col]).dt.floor('D')
    ts_count = ts.groupby(['__date', sentiment_col]).size().reset_index(name='count')
    if not ts_count.empty:
        fig2 = px.line(ts_count, x='__date', y='count', color=sentiment_col, markers=True, title='Trend per hari')
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.write("Tidak ada data untuk rentang tanggal/label yang dipilih.")

# Tabel contoh data
st.subheader("Contoh Data (hasil filter)")
st.dataframe(filtered[[text_col, sentiment_col] if sentiment_col in filtered.columns else [text_col]].head(200))

# Wordcloud per label (top 3)
st.subheader("Wordcloud per Sentiment (Top 3)")
if sentiment_col and sentiment_col in filtered.columns:
    top_labels = filtered[sentiment_col].value_counts().nlargest(3).index.tolist()
    cols = st.columns(len(top_labels)) if top_labels else []
    for i, label in enumerate(top_labels):
        with cols[i]:
            sub = filtered[filtered[sentiment_col] == label]
            if text_col not in sub.columns:
                st.write("Kolom teks tidak ditemukan.")
                continue
            wc = generate_wordcloud(sub[text_col])
            if wc is None:
                st.write("Tidak ada teks untuk wordcloud.")
                continue
            fig, ax = plt.subplots(figsize=(6,3))
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
else:
    st.info("Wordcloud memerlukan kolom sentiment dan teks.")

# Top words table
st.subheader("Kata Paling Sering (Top 30)")
if text_col in filtered.columns:
    all_text = filtered[text_col].fillna("").astype(str).str.lower().str.cat(sep=" ")
    words = [w for w in all_text.split() if len(w) > 2]
    from collections import Counter
    wcounter = Counter(words)
    top = pd.DataFrame(wcounter.most_common(30), columns=['word', 'count'])
    st.table(top)
else:
    st.info("Kolom teks tidak ditemukan untuk menghitung kata.")

# Export hasil filter
st.subheader("Ekspor Data")
dl_link = df_to_download_link(filtered, "filtered_dataset.csv")
st.markdown(f"[Download filtered dataset]({dl_link})")

st.markdown("---")
st.markdown("Catatan: untuk fitur tambahan (mis. confusion matrix, classification report, thresholding confidence), beri tahu kolom mana yang berisi true label dan prediksi.")