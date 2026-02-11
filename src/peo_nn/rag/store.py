from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


@dataclass
class Doc:
    doc_id: str
    title: str
    text: str


@dataclass
class RagIndex:
    docs: List[Doc]
    vectorizer: TfidfVectorizer
    matrix: Any  # sparse

    def query(self, q: str, top_k: int = 5) -> List[Tuple[Doc, float]]:
        if not q.strip():
            return []
        v = self.vectorizer.transform([q])
        scores = (self.matrix @ v.T).toarray().reshape(-1)
        idx = np.argsort(-scores)[:top_k]
        out = []
        for i in idx:
            if scores[i] <= 0:
                continue
            out.append((self.docs[int(i)], float(scores[i])))
        return out


def build_index(docs: List[Doc]) -> RagIndex:
    vec = TfidfVectorizer(stop_words="english", max_features=5000)
    texts = [d.title + "\n" + d.text for d in docs]
    mat = vec.fit_transform(texts)
    return RagIndex(docs=docs, vectorizer=vec, matrix=mat)


def save_index(path: str | Path, index: RagIndex) -> None:
    joblib.dump(index, str(path))


def load_index(path: str | Path) -> RagIndex:
    return joblib.load(str(path))


def build_run_docs(run_dir: str | Path) -> List[Doc]:
    run_dir = Path(run_dir)
    docs: List[Doc] = []

    def _read_text(p: Path, max_chars: int = 20_000) -> str:
        """Best-effort text loader.

        RAG is retrieval-only (no LLM), so returning raw text is fine.
        We cap size to keep the index small.
        """
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            try:
                txt = p.read_bytes().decode("utf-8", errors="ignore")
            except Exception:
                return ""
        txt = txt.strip()
        if len(txt) > max_chars:
            return txt[:max_chars] + "\n...<truncated>"
        return txt

    # metadata
    meta_path = run_dir / "metadata.json"
    if meta_path.exists():
        docs.append(Doc(doc_id="metadata", title="Run metadata", text=_read_text(meta_path)))
    schema_path = run_dir / "schema.json"
    if schema_path.exists():
        docs.append(Doc(doc_id="schema", title="Run schema", text=_read_text(schema_path)))

    # update artifacts (if any)
    for p in [
        run_dir / "conformal.json",
        run_dir / "update_report.json",
        run_dir / "new_data_zscores.csv",
        run_dir / "drift_report.json",
        run_dir / "drift_state.json",
        run_dir / "drift_points.csv",
        run_dir / "pending_new_data.csv",
        run_dir / "quarantine_new_data.csv",
    ]:
        if p.exists():
            docs.append(Doc(doc_id=p.stem, title=f"Run artifact: {p.name}", text=_read_text(p)))

    # local docs snapshot (optional)
    for p in sorted(run_dir.glob("*.md")):
        docs.append(Doc(doc_id=p.stem, title=f"Run doc: {p.name}", text=_read_text(p)))

    # DoE per target
    targets_dir = run_dir / "targets"
    if targets_dir.exists():
        for p in sorted(targets_dir.glob("*.json")):
            docs.append(Doc(doc_id=p.stem, title=p.stem, text=_read_text(p)))
    return docs
