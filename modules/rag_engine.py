from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from config.llm_client import generate_text


class PolicyRAGEngine:
    def __init__(self, docs_dir: str = "docs", chunk_size: int = 320, overlap: int = 60):
        self.chunks: list[dict] = []
        self._load_and_chunk(Path(docs_dir), chunk_size, overlap)
        texts = [c["text"] for c in self.chunks] or ["No documents loaded."]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(texts)

    def _load_and_chunk(self, docs_dir: Path, chunk_size: int, overlap: int) -> None:
        if not docs_dir.exists():
            return
        for path in sorted(docs_dir.glob("*.txt")):
            content = path.read_text(encoding="utf-8", errors="ignore").strip()
            step = max(1, chunk_size - overlap)
            for idx in range(0, len(content), step):
                piece = content[idx : idx + chunk_size].strip()
                if piece:
                    self.chunks.append({"source": path.name, "text": piece})

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        if not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = scores.argsort()[::-1][:top_k]
        return [
            {**self.chunks[i], "score": float(scores[i])}
            for i in top_idx
            if scores[i] > 0.02
        ]

    def answer(self, question: str, language: str = "English") -> dict:
        hits = self.retrieve(question, top_k=4)
        is_roman = language.strip().lower() == "roman urdu"
        if not hits:
            msg = (
                "Policy documents mein is sawal ke liye kaafi maloomat maujood nahi hain."
                if is_roman
                else "Insufficient supporting information in the company policy documents to answer this question."
            )
            return {"answer": msg, "citations": [], "chunks": []}

        citations = sorted({h["source"] for h in hits})
        excerpts_text = " ".join(f"[{h['source']}] {h['text']}" for h in hits[:2])
        fallback = (
            f"(Quota fallback — retrieved policy excerpts) {excerpts_text}"
            if not is_roman
            else f"(API quota limit reached — retrieved policy excerpts) {excerpts_text}"
        )

        context_block = "\n\n".join(f"[{h['source']}] {h['text']}" for h in hits)
        lang_rule = (
            "Write the final answer strictly in clear, natural Roman Urdu while keeping policy filenames like [Warranty_Policy.txt] and PKR numbers exact."
            if is_roman
            else "Write the final answer in clear, concise English."
        )
        prompt = (
            "Answer ONLY from the policy excerpts below. Cite exact filenames in brackets like [Warranty_Policy.txt]. "
            "If the excerpts do not contain enough info, state clearly that information is insufficient.\n"
            f"{lang_rule}\n\n"
            f"Excerpts:\n{context_block}\n\nQuestion: {question}"
        )
        reply = generate_text(prompt, temperature=0.1, fallback_text=fallback)
        return {"answer": reply, "citations": citations, "chunks": hits}
