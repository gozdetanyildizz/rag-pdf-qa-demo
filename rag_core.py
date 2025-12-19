# rag_core.py
from __future__ import annotations

# Transformers'ın TensorFlow/Flax import etmesini engelle (Windows + conda uyumu)
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

import re
from io import BytesIO
from typing import List, Dict, Any, Tuple, Optional

from pypdf import PdfReader

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# -----------------------------
# PDF OKUMA
# -----------------------------
def load_pdf_pages(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    """
    PDF'i sayfa sayfa okuyup metni çıkarır.
    Her sayfayı {"page": 1, "text": "..."} formatında döndürür.
    """
    reader = PdfReader(BytesIO(pdf_bytes))
    pages: List[Dict[str, Any]] = []
    for idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": idx + 1, "text": text})
    return pages


# -----------------------------
# VECTORSTORE (FAISS)
# -----------------------------
def build_vectorstore_from_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = 400,
    chunk_overlap: int = 80,
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
) -> FAISS:
    """
    Sayfa metinlerini chunk'lara böler ve FAISS index oluşturur.
    Metadatalara sayfa numarası ekler.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    docs = []
    for p in pages:
        docs.extend(splitter.create_documents([p["text"]], metadatas=[{"page": p["page"]}]))

    embed_model = HuggingFaceEmbeddings(
        model_name=embedding_model,
        encode_kwargs={"normalize_embeddings": True}
    )

    return FAISS.from_documents(docs, embed_model)


# -----------------------------
# LLM (CPU) YÜKLEME
# -----------------------------
def load_llm(model_name: str = "Qwen/Qwen2-0.5B-Instruct"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cpu")
    model.eval()
    return tokenizer, model


def _generate_text(tokenizer, model, prompt: str, max_new_tokens: int = 180) -> str:
    """
    Stabil üretim: do_sample=False + tekrar azaltma
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.12,
            no_repeat_ngram_size=4,
        )

    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # prompt'u tekrar yazdıysa kes
    if text.startswith(prompt):
        text = text[len(prompt):].strip()

    return text.strip()


# -----------------------------
# LLM-only (RAG yok) cevap
# -----------------------------
def llm_only_answer(question: str, tokenizer, model) -> str:
    prompt = (
        "Aşağıdaki soruyu 2-3 cümle ile yanıtla.\n"
        f"Soru: {question}\n"
        "Cevap:"
    )
    return _generate_text(tokenizer, model, prompt, max_new_tokens=120)


# ============================================================
# ✅ EK: Hallucination azaltmak için KURAL TABANLI cevaplar
# ============================================================
def _is_deadline_question(question: str) -> bool:
    q = question.lower()
    return ("son teslim" in q) or ("teslim tarihi" in q) or ("deadline" in q)


def _extract_deadline_from_text(text: str) -> Optional[str]:
    """
    Chunk'larda geçen:
      "Son Teslim Tarihi: 15 Nisan 2025 Saat: 23:59"
    benzeri satırları yakalar.

    Not: Bazı PDF'lerde "Son Teslim Tarihi:" ayrı satır, tarih bir sonraki satırda olabilir.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    # 1) Aynı satırda olan format
    for ln in lines:
        m = re.search(
            r"(son\s+teslim\s+tarihi|teslim\s+tarihi)\s*:\s*(.+)$",
            ln,
            flags=re.IGNORECASE
        )
        if m:
            val = m.group(2).strip()
            if val:
                return val

    # 2) "Son Teslim Tarihi:" satır, tarih sonraki satır
    for i, ln in enumerate(lines):
        if re.match(r"(?i)^(son\s+teslim\s+tarihi|teslim\s+tarihi)\s*:\s*$", ln):
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt:
                    return nxt

    return None


def _clean_llm_answer(ans: str) -> str:
    """
    Küçük modeller bazen:
    - "SORU:", "BAĞLAM:", "DEĞER:" gibi başlıklar ekleyebiliyor
    - Gereksiz uzatabiliyor
    Bu fonksiyon cevabı sunumluk hale getirir.
    """
    if not ans:
        return ""

    a = ans.strip()

    # Baştaki "CEVAP:" gibi etiketleri temizle
    a = re.sub(r"^\s*(cevap)\s*:\s*", "", a, flags=re.IGNORECASE)

    # Model bazen tekrar "SORU:" yazıp devam ediyor -> oradan sonrası çöp kabul et
    a = re.split(r"\bSORU\b\s*[:：]", a, maxsplit=1)[0].strip()

    # "BAĞLAM" başlığından sonrası genelde gereksiz
    a = re.split(r"\bBAĞLAM\b", a, maxsplit=1)[0].strip()

    # Fazla whitespace
    a = re.sub(r"\s+", " ", a).strip()

    # İlk 1-2 cümleye indir (sunum için ideal)
    parts = re.split(r"(?<=[.!?])\s+", a)
    a = " ".join(parts[:2]).strip()

    return a


# -----------------------------
# RAG cevap (kaynak + sayfa + skor)
# -----------------------------
def rag_answer(
    question: str,
    vectorstore: FAISS,
    tokenizer,
    model,
    k: int = 3,
    distance_threshold: float = 2.2,
) -> Tuple[str, List[Dict[str, Any]], float]:
    """
    1) FAISS retrieval ile top-k chunk getir
    2) Skor (distance) eşik üstündeyse cevap üretme (hallucination guard)
    3) Eşik altındaysa sadece bağlama dayalı cevap üret

    EK:
    - "Son teslim tarihi" gibi sorularda LLM'e bırakmadan, chunk içinden regex ile cevap ver.
    - LLM cevabını temizleyip 1-2 cümleye indir.
    """
    docs_and_scores = vectorstore.similarity_search_with_score(question, k=k)
    if not docs_and_scores:
        return "❌ Bu bilgi belgede bulunmamaktadır.", [], 999.0

    best_score = float(docs_and_scores[0][1])

    sources: List[Dict[str, Any]] = []
    context_blocks = []
    for i, (doc, score) in enumerate(docs_and_scores, start=1):
        page_no = doc.metadata.get("page", "?")
        sources.append({"rank": i, "page": page_no, "score": float(score), "text": doc.page_content})
        context_blocks.append(f"[Sayfa {page_no}]\n{doc.page_content}")

    # ✅ EK (KURAL TABANLI): Son teslim tarihi sorusu -> chunk içinden kesin çek
    if _is_deadline_question(question):
        joined = "\n".join([s["text"] for s in sources])
        deadline = _extract_deadline_from_text(joined)
        if deadline:
            return f"Son teslim tarihi: {deadline}", sources, best_score
        # deadline bulamadıysa normal akışa devam

    # Guardrail (bağlam alakasızsa cevap verme)
    if best_score > distance_threshold:
        return "❌ Bu bilgi belgede bulunmamaktadır.", sources, best_score

    context = "\n\n".join(context_blocks)

    prompt = f"""
Sadece aşağıdaki BAĞLAM'a dayanarak cevap ver.
- BAĞLAM’da yoksa: "Bu bilgi belgede bulunmamaktadır." yaz.
- Cevabı 1-2 cümle ile kısa ve net yaz.
- Sadece cevabı yaz; "SORU/BAĞLAM/DEĞER" gibi başlıklar yazma.
- Ek bilgi uydurma.

BAĞLAM:
{context}

SORU: {question}

CEVAP:
""".strip()

    answer = _generate_text(tokenizer, model, prompt, max_new_tokens=140)
    answer = _clean_llm_answer(answer)

    if not answer:
        answer = "❌ Bu bilgi belgede bulunmamaktadır."

    # Eğer model yine de saçmalayıp "Bu bilgi..." yerine alakasız şey yazdıysa,
    # en azından guardrail mantığına sadık kalalım:
    if ("bu bilgi belgede bulunmamaktadır" in answer.lower()) and len(answer) > 80:
        answer = "❌ Bu bilgi belgede bulunmamaktadır."

    return answer, sources, best_score


# ============================================================
# ✅ OTOMATİK KISA ÖZET (LLM YOK → uydurma yok)
# ============================================================

MONTHS_TR = r"(?:Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık)"


def _uniq_keep_order(items: List[str]) -> List[str]:
    out, seen = [], set()
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _extract_dates(text: str) -> List[str]:
    patterns = [
        r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b",           # 19.12.2025
        r"\b\d{4}-\d{2}-\d{2}\b",                         # 2025-12-19
        rf"\b\d{{1,2}}\s+{MONTHS_TR}\s+\d{{4}}\b",        # 19 Aralık 2025
        rf"\b{MONTHS_TR}\s+\d{{4}}\b",                    # Aralık 2025
    ]
    found = []
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            found.append(m.group(0))  # ✅ tam eşleşme
    return _uniq_keep_order(found)[:8]


def _extract_numbers(text: str) -> List[str]:
    nums = re.findall(r"\b\d{2,}\b", text)
    return _uniq_keep_order(nums)[:12]


def _extract_urls(text: str) -> List[str]:
    urls = re.findall(r"(https?://\S+)", text)
    urls = [u.strip().rstrip(").,]") for u in urls]
    return _uniq_keep_order(urls)[:5]


def summarize_pdf_short(pages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    ✅ LLM kullanmadan, PDF içindeki satırlardan 'uydurmasız' kısa özet üretir.
    - Başlık (BAŞLIK: varsa yakalar)
    - X: Y formatlı satırları madde yapar
    - numaralı maddeler 1) / 1. gibi satırları ekler
    - tarihler, sayılar, linkler listeler
    """
    full_text = "\n".join([p["text"] for p in pages if p.get("text")])
    lines = [l.strip() for l in full_text.splitlines() if l.strip()]

    # Başlık yakalama
    title = None
    for ln in lines[:15]:
        m = re.match(r"^\s*BAŞLIK\s*:\s*(.+)\s*$", ln, flags=re.IGNORECASE)
        if m:
            title = m.group(1).strip()
            break
    if not title:
        title = lines[0][:80] if lines else "PDF Özeti"

    bullets: List[str] = []

    # X: Y satırlarını topla
    kv_re = re.compile(r"^\s*([A-Za-zÇĞİÖŞÜİ0-9()./\- ]{2,50})\s*:\s*(.+?)\s*$")
    for ln in lines:
        m = kv_re.match(ln)
        if m:
            key = m.group(1).strip()
            val = m.group(2).strip()
            if len(val) >= 2:
                bullets.append(f"{key}: {val}")

    bullets = _uniq_keep_order(bullets)

    # Eğer azsa numaralı satırları da ekle
    if len(bullets) < 4:
        for ln in lines:
            if re.match(r"^\d+\)", ln) or re.match(r"^\d+\.", ln):
                bullets.append(ln[:220])
        bullets = _uniq_keep_order(bullets)

    bullets = bullets[:6]

    dates = _extract_dates(full_text)
    numbers = _extract_numbers(full_text)
    urls = _extract_urls(full_text)

    summary_text = (
        f"Konu: {title}\n\n"
        "Özet Maddeleri:\n" +
        "\n".join([f"- {b}" for b in bullets])
    )

    return {
        "summary": summary_text,
        "title": title,
        "bullets": bullets,
        "dates": dates,
        "numbers": numbers,
        "urls": urls,
    }
