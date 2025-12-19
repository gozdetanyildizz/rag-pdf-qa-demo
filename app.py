# app.py
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

import streamlit as st

from rag_core import (
    load_pdf_pages,
    build_vectorstore_from_pages,
    load_llm,
    rag_answer,
    llm_only_answer,
    summarize_pdf_short,
)

st.set_page_config(page_title="RAG Demo", layout="wide")

st.title("📚 RAG Demo — Halüsinasyon Azaltma")
st.caption("PDF’den bilgi çekerek (RAG) uydurma cevapları azaltır: LLM-only vs RAG karşılaştırması.")


# -----------------------------
# Sidebar Ayarlar
# -----------------------------
with st.sidebar:
    st.header("⚙️ Ayarlar")

    k = st.slider("Retrieval k (kaç parça getirilsin?)", 1, 6, 3)

    distance_threshold = st.slider(
        "Bağlam yoksa cevap verme eşiği (distance)",
        0.20, 3.00, 2.20, 0.05
    )

    chunk_size = st.slider("Chunk boyutu", 200, 900, 400, 50)
    chunk_overlap = st.slider("Chunk overlap", 0, 250, 80, 10)

    strict_mode = st.checkbox("Sıkı mod (bağlam yoksa cevap verme)", value=True)

    st.markdown("---")
    auto_summary = st.checkbox("PDF yüklenince otomatik kısa özet göster", value=True)
    st.write("📌 Not: Distance küçükse daha alakalı demektir (FAISS L2).")


# -----------------------------
# LLM Cache
# -----------------------------
@st.cache_resource(show_spinner=True)
def get_llm_cached():
    return load_llm()

tokenizer, model = get_llm_cached()


# -----------------------------
# PDF Yükleme
# -----------------------------
uploaded = st.file_uploader("📄 PDF yükle (veya klasörde sample.pdf varsa onu kullan)", type=["pdf"])

pdf_bytes = None
pdf_name = None

if uploaded is not None:
    pdf_bytes = uploaded.read()
    pdf_name = uploaded.name
else:
    if os.path.exists("sample.pdf"):
        with open("sample.pdf", "rb") as f:
            pdf_bytes = f.read()
        pdf_name = "sample.pdf"

if not pdf_bytes:
    st.warning("Lütfen bir PDF yükle veya klasöre sample.pdf koy.")
    st.stop()

# Küçük bilgi satırı
if pdf_name:
    st.info(f"📄 Yüklü PDF: **{pdf_name}** | Boyut: **{len(pdf_bytes)/1024:.1f} KB**")


# -----------------------------
# PDF -> Pages + Vectorstore Cache
# -----------------------------
@st.cache_resource(show_spinner=True)
def build_cached(pdf_bytes: bytes, chunk_size: int, chunk_overlap: int):
    pages = load_pdf_pages(pdf_bytes)
    if not pages:
        raise ValueError("PDF’den metin çıkarılamadı (tarama olabilir). Başka bir PDF dene.")
    vs = build_vectorstore_from_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return pages, vs

try:
    pages, vectorstore = build_cached(pdf_bytes, chunk_size, chunk_overlap)
except Exception as e:
    st.error(f"PDF okunamadı: {e}")
    st.stop()

st.success(f"✅ PDF hazır: {len(pages)} sayfadan metin çıkarıldı ve index oluşturuldu.")


# -----------------------------
# ✅ Kısa Özet (LLM yok → uydurma yok)
#    (Önceden özet için tekrar load_pdf_pages çağrılıyordu; artık pages üzerinden gidiyoruz.)
# -----------------------------
def render_summary():
    out = summarize_pdf_short(pages)

    with st.expander("🧾 Kısa Özet (otomatik)", expanded=True):
        st.text(out["summary"])

        if out.get("dates"):
            st.markdown("**📅 Metinde geçen tarihler:** " + ", ".join(out["dates"]))
        if out.get("numbers"):
            st.markdown("**🔢 Öne çıkan sayılar:** " + ", ".join(out["numbers"]))
        if out.get("urls"):
            st.markdown("**🔗 Linkler:** " + ", ".join(out["urls"]))

if auto_summary:
    render_summary()
else:
    # Otomatik kapalıysa butonla çalıştır
    if st.button("🧾 Dokümanı Özetle"):
        render_summary()

st.markdown("---")


# -----------------------------
# Soru-Cevap
# -----------------------------
question = st.text_input(
    "❓ Sorunuzu yazın",
    placeholder="Örn: Dokümanın amacı nedir? / Son teslim tarihi nedir? / İstenilenler neler?"
)

btn = st.button("Cevapla")

if btn and question.strip():
    col1, col2 = st.columns(2)

    # LLM-only
    with col1:
        st.subheader("❌ Normal LLM (RAG yok)")
        with st.spinner("LLM-only cevap üretiliyor..."):
            plain = llm_only_answer(question, tokenizer, model)
        st.write(plain)

    # RAG
    with col2:
        st.subheader("✅ RAG (Kaynaklı + Sayfa Numaralı)")
        with st.spinner("RAG cevap üretiliyor..."):
            th = distance_threshold if strict_mode else 999.0
            answer, sources, best_score = rag_answer(
                question=question,
                vectorstore=vectorstore,
                tokenizer=tokenizer,
                model=model,
                k=k,
                distance_threshold=th
            )

        st.write(answer)
        st.caption(f"🔎 En iyi match score (distance): {best_score:.4f} | Eşik: {th:.2f}")

        if sources:
            st.markdown("### 📌 Kaynaklar (Sayfa + Skor)")
            for s in sources:
                st.markdown(
                    f"- **Kaynak {s['rank']}** → **Sayfa {s['page']}**, score: `{s['score']:.4f}`"
                )

            with st.expander("🔎 Getirilen metin parçalarını (chunk) göster"):
                for s in sources:
                    st.markdown(f"**Kaynak {s['rank']} | Sayfa {s['page']} | score {s['score']:.4f}**")
                    st.code(s["text"][:2000])
