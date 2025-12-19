# RAG Demo — PDF Tabanlı Soru-Cevap (Halüsinasyon Azaltma)

Bu proje, bir PDF dokümanını kaynak olarak kullanarak **RAG (Retrieval-Augmented Generation)** yaklaşımıyla soru-cevap üretir.  
Amaç, **LLM-only** (sadece model) cevaplara kıyasla **halüsinasyon/uydurma** cevapları azaltmak ve cevapların **kaynak (sayfa + chunk)** ile doğrulanabilmesini sağlamaktır.

## ✨ Özellikler
- ✅ PDF yükleme ve sayfa sayfa metin çıkarma
- ✅ Chunking (parçalama) + Embedding + **FAISS** ile benzerlik araması (retrieval)
- ✅ **RAG cevap**: PDF’den bağlam çekerek kaynaklı cevap üretme
- ✅ **Kaynak gösterimi**: sayfa numarası + skor + getirilen chunk’ları görüntüleme
- ✅ **Sıkı mod (anti-hallucination)**: PDF’de yeterli bağlam yoksa cevap üretmeme  
  (“Bu bilgi belgede bulunmamaktadır.”)
- ✅ PDF yüklenince **otomatik kısa özet** gösterimi (genel özet + tarihler + sayılar)

## 🧠 Kullanılan Teknolojiler
- Python
- Streamlit
- LangChain (community)
- HuggingFace Transformers / Pipeline (CPU uyumlu)
- sentence-transformers (embedding)
- FAISS (vektör veritabanı)
- PyPDF (PDF okuma)

## 📁 Proje Yapısı
- `app.py` : Streamlit arayüz (PDF yükleme, ayarlar, LLM-only vs RAG karşılaştırma, kısa özet gösterimi)
- `rag_core.py` : Çekirdek RAG mantığı (PDF okuma, chunking, embedding, FAISS index, retrieval, eşik kontrolü)

## ⚙️ Kurulum
> Öneri: Conda ortamında çalıştırın.

```bash
pip install -r requirements.txt

▶️ Çalıştırma
streamlit run app.py

