"""
Small retrieval engine used by the assistant in this folder.

Steps: read PDF -> clean -> chunk (page number kept) -> index -> hybrid search
       -> grounded answer with citations.

Search mixes two views of the text:
  * BM25  - good for exact terms (rule numbers, part names, drug names)
  * LSA   - TF-IDF reduced with SVD, good for related wording
The two rankings are merged with Reciprocal Rank Fusion.

By default answers are extractive: sentences are copied from the document, never
invented. To let an LLM write the answer, set these before running:
  LLM_API_KEY    key for any OpenAI-compatible service
  LLM_BASE_URL   optional, e.g. http://localhost:11434/v1 for Ollama
  LLM_MODEL      optional, default gpt-4o-mini
"""
import hashlib
import json
import os
import pickle
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PROJECT_DATA", HERE / "data"))
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

QUESTION_WORDS = {"what", "how", "why", "when", "which", "who", "where", "does", "do", "did",
                  "is", "are", "can", "should", "would", "explain", "describe", "tell", "show",
                  "give", "list", "me", "please", "main", "different", "used", "use", "need",
                  "mean", "means", "meant", "many", "much", "summarize", "summarise", "common", "happens",
                  "work", "works"}
STOP = set(ENGLISH_STOP_WORDS) | QUESTION_WORDS


# ---------- text ----------
def stem(word):
    """Very light stemmer so 'charges' matches 'charge' and 'testing' matches 'test'."""
    if word.endswith("ly") and len(word) > 6:
        word = word[:-2]
    for end in ("ages", "age", "ingly", "edly", "ings", "ing", "ied", "ies", "ed", "es", "s"):
        if word.endswith(end) and len(word) - len(end) >= 3:
            word = word[: -len(end)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def tokenize(text):
    words = re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())
    parts = []
    for w in words:
        parts.append(w)
        if "-" in w:
            parts += w.split("-")
    return [stem(w) for w in parts if w not in STOP and (len(w) > 1 or w.isdigit())]


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    # the look-behinds stop us splitting after "Fig." "e.g." "No." and single initials
    parts = re.split(r"(?<!\bFig\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bNo\.)(?<!\bRs\.)(?<!\b[A-Z]\.)"
                     r"(?<=[.!?])\s+(?=[A-Z0-9(\"•])", text)
    return [p.strip() for p in parts if p.strip()]


def read_pdf(path, first=1, last=None, ocr=False, drop_repeated=True):
    """Return [(page_number, text)]. Lines repeated on most pages (headers) are dropped."""
    doc = pymupdf.open(path)
    pages = []
    for number in range(first, min(last or len(doc), len(doc)) + 1):
        page = doc[number - 1]
        text = page.get_text()
        if ocr and len(text.strip()) < 40:
            text = ocr_page(page)
        pages.append((number, text))
    seen = Counter()
    for _, text in pages:
        seen.update({re.sub(r"\d+", "#", l.strip()) for l in text.splitlines() if l.strip()})
    limit = max(8, 0.3 * len(pages)) if drop_repeated else float("inf")
    cleaned = []
    for number, text in pages:
        lines = [l for l in text.splitlines()
                 if l.strip() and seen[re.sub(r"\d+", "#", l.strip())] <= limit]
        text = "\n".join(lines)
        text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)           # join hyphenated words
        text = text.replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\xad", "")
        cleaned.append((number, text))
    return cleaned


def ocr_page(page):
    """Used only for scanned pages. Needs the Tesseract program to be installed."""
    import subprocess
    png = page.get_pixmap(dpi=200).tobytes("png")
    done = subprocess.run(["tesseract", "-", "-"], input=png, capture_output=True)
    return done.stdout.decode("utf8", "ignore")


# ---------- chunks ----------
@dataclass
class Chunk:
    text: str
    source: str
    page: int
    section: str = ""
    meta: dict = field(default_factory=dict)

    def cite(self):
        where = f"{self.source}, p.{self.page}" if self.page else self.source
        return f"{where}, {self.section}" if self.section else where


def chunk_pages(pages, source, heading=None, size=170, overlap=35):
    """Cut pages into overlapping word windows. `heading` is a regex that marks section titles."""
    chunks, section = [], ""
    for number, text in pages:
        blocks, current = [], []
        for line in text.splitlines():
            found = heading and re.match(heading, line.strip())
            if found:
                if current:
                    blocks.append((section, " ".join(current)))
                section, current = re.sub(r"\s+", " ", line.strip())[:90], []
            current.append(line.strip())
        if current:
            blocks.append((section, " ".join(current)))
        for name, block in blocks:
            words = block.split()
            for start in range(0, max(1, len(words)), size - overlap):
                piece = words[start:start + size]
                if len(piece) < 12 and start:
                    break
                if len(piece) >= 6:
                    chunks.append(Chunk(" ".join(piece), source, number, name))
                if start + size >= len(words):
                    break
    return chunks


# ---------- index ----------
class HybridIndex:
    def __init__(self, chunks, k1=1.4, b=0.7, dims=200):
        self.chunks = chunks
        texts = [f"{c.section} {c.text}" for c in chunks]
        self.vec = CountVectorizer(analyzer=tokenize, min_df=1, max_features=300000)
        counts = self.vec.fit_transform(texts).tocsr().astype(np.float32)
        length = np.asarray(counts.sum(axis=1)).ravel()
        df = np.bincount(counts.indices, minlength=counts.shape[1])
        self.idf = np.log(1 + (len(chunks) - df + 0.5) / (df + 0.5))
        rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
        norm = k1 * (1 - b + b * length[rows] / length.mean())
        weight = counts.data * (k1 + 1) / (counts.data + norm) * self.idf[counts.indices]
        self.bm25 = sparse.csr_matrix((weight, counts.indices, counts.indptr), counts.shape).tocsc()
        self.tfidf = TfidfTransformer(sublinear_tf=True)
        matrix = self.tfidf.fit_transform(counts)
        dims = min(dims, min(matrix.shape) - 1)
        self.svd = TruncatedSVD(dims, random_state=0)
        self.dense = normalize(self.svd.fit_transform(matrix)).astype(np.float32)

    def _bm25_scores(self, query):
        ids = [self.vec.vocabulary_[t] for t in set(tokenize(query)) if t in self.vec.vocabulary_]
        if not ids:
            return np.zeros(len(self.chunks))
        return np.asarray(self.bm25[:, ids].sum(axis=1)).ravel()

    def _lsa_scores(self, query):
        q = self.tfidf.transform(self.vec.transform([query]).astype(np.float32))
        if q.nnz == 0:
            return np.zeros(len(self.chunks))
        return self.dense @ normalize(self.svd.transform(q))[0]

    def search(self, query, k=5, mode="hybrid", where=None):
        """Return [(chunk, score)]. `where` is an optional filter on chunks."""
        allowed = np.array([where(c) for c in self.chunks]) if where else None
        lists = []
        if mode in ("hybrid", "bm25"):
            lists.append((self._bm25_scores(query), 1.0))
        if mode in ("hybrid", "lsa"):
            lists.append((self._lsa_scores(query), 0.5))
        fused = Counter()
        for scores, weight in lists:
            if allowed is not None:
                scores = np.where(allowed, scores, -1)
            best = np.argsort(-scores)[:60]
            for rank, i in enumerate(best):
                if scores[i] > 0:
                    fused[int(i)] += weight / (20 + rank)
        return [(self.chunks[i], s) for i, s in fused.most_common(k)]

    def weight_of(self, term):
        i = self.vec.vocabulary_.get(term)
        return float(self.idf[i]) if i is not None else float(self.idf.max())

    def coverage(self, query, text):
        """Share of the question's (idf-weighted) terms that appear in the text."""
        terms = set(tokenize(query))
        total = sum(self.weight_of(t) for t in terms)
        found = set(tokenize(text))
        return sum(self.weight_of(t) for t in terms if t in found) / total if total else 0.0


def cached_index(name, build):
    """Build the index once and keep it in outputs/ so the next start is quick."""
    stamp = hashlib.md5(json.dumps(sorted((p.name, p.stat().st_size) for p in DATA.iterdir())
                                   ).encode()).hexdigest()[:8]
    path = OUT / f"index_{name}_{stamp}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    index = HybridIndex(build())
    path.write_bytes(pickle.dumps(index))
    return index


# ---------- answers ----------
NOT_FOUND = "I could not find this in the documents, so I will not guess."


def is_readable(sentence):
    """Reject table fragments, contents pages and headings."""
    words = sentence.split()
    if sentence[:1].islower() or not 7 <= len(words) <= 70 or sentence.count(". .") or "...." in sentence:
        return False
    letters = sum(ch.isalpha() for ch in sentence) / len(sentence)
    lower = sum(w[:1].islower() for w in words) / len(words)
    return letters > 0.65 and lower > 0.45


# What a good answer sentence looks like for each kind of question.
CUES = [
    (r"\bhow (do|does|did)\b.*\b(work|act|kill)|mechanism", r"\b(inhibit\w*|block\w*|interfer\w*|prevent\w*|bind\w*|by means of|"
     r"produces?|measures?|mechanism|acts? (by|on|as)|reduces?|antagonist)\b"),
    (r"\b(symptoms?|features?|signs?)\b", r"\b(symptoms?|signs?|present\w* with|manifest\w*|features?|characteri[sz]ed|include)\b"),
    (r"\b(causes?|why)\b", r"\b(caused? by|causes?|due to|result\w* (of|from|in)|because|leads? to)\b"),
    (r"\b(treat\w*|manage\w*|mitigat\w*|prevent\w*|protect\w*)\b", r"\b(treat\w*|therapy|should|recommend\w*|managed?|protect\w*|prevent\w*|administ\w*)\b"),
    (r"\b(diagnos\w*|detect\w*|identif\w*)\b", r"\b(diagnos\w*|test\w*|examination|detect\w*|confirm\w*|reveal\w*|perform\w*)\b"),
    (r"\bhow (much|many|often|long)|percentage|amount|\bwhen\b", r"\d|per ?cent|once|every|annual\w*|at least"),
]


def pick_sentences(index, query, hits, limit=4):
    terms = set(tokenize(query))
    cues = [re.compile(cue, re.I) for ask, cue in CUES if re.search(ask, query, re.I)]
    asked = re.match(r"\W*(?:what (?:is|are)|define|explain)\s+(?:the |an? )?(.+?)\W*$", query, re.I)
    subject = tokenize(asked[1])[:4] if asked else []
    pool = []
    for rank, (chunk, _) in enumerate(hits):
        sentences = split_sentences(chunk.text)
        for pos, s in enumerate(sentences):
            if not is_readable(s):
                continue
            tokens = set(tokenize(s))
            score = sum(index.weight_of(t) for t in terms & tokens)
            score *= 1 / (1 + 0.12 * rank)
            if any(c.search(s) for c in cues):
                score *= 1.5
            opening = tokenize(" ".join(s.split()[:8]))
            if subject and set(subject) <= set(opening) and re.search(
                    r"\b(is|are|means?|refers? to|defined as|called|consists? of|involves?|provides?)\b", s):
                score *= 1.6                                # "X is ..." answers "What is X?"
            if score > 0:
                pool.append([score, rank, pos, s, tokens])
    chosen = []
    while pool and len(chosen) < limit:
        pool.sort(key=lambda x: -x[0])
        best = pool.pop(0)
        if chosen and best[0] < 0.3 * chosen[0][0]:
            break
        chosen.append(best)
        for other in pool:                      # push down near-duplicates
            same = len(best[4] & other[4]) / max(1, len(best[4] | other[4]))
            other[0] *= 0.05 if same > 0.6 else 1 - 0.5 * same
    chosen.sort(key=lambda x: (x[1], x[2]))
    return [(s, rank + 1) for _, rank, _, s, _ in chosen]


def ask_llm(system, user):
    key = os.environ.get("LLM_API_KEY")
    base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    body = {"model": os.environ.get("LLM_MODEL", "gpt-4o-mini"), "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    request = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=90) as reply:
        return json.load(reply)["choices"][0]["message"]["content"].strip()


def llm_enabled():
    return bool(os.environ.get("LLM_API_KEY"))


SYSTEM = ("Answer only from the numbered passages. Put the passage number like [1] after each claim. "
          "If the passages do not contain the answer, say you could not find it.")


def answer(index, query, k=5, where=None, limit=4, min_coverage=0.5, system=SYSTEM):
    """Return {'answer', 'sources', 'found', 'mode'}."""
    hits = index.search(query, k, where=where)
    support = max((index.coverage(query, c.section + " " + c.text) for c, _ in hits), default=0)
    result = {"question": query, "found": False, "mode": "extractive", "support": round(support, 2),
              "answer": NOT_FOUND, "sources": []}
    if support < min_coverage:
        return result
    if llm_enabled():
        passages = "\n\n".join(f"[{i}] ({c.cite()}) {c.text}" for i, (c, _) in enumerate(hits, 1))
        text = ask_llm(system, f"{passages}\n\nQuestion: {query}")
        result.update(answer=text, mode="llm", found=True)
        used = range(1, len(hits) + 1)
    else:
        picked = pick_sentences(index, query, hits, limit)
        if not picked:
            return result
        result.update(answer="\n".join(f"- {s} [{n}]" for s, n in picked), found=True)
        used = sorted({n for _, n in picked})
    result["sources"] = [{"n": n, "cite": hits[n - 1][0].cite(), "text": hits[n - 1][0].text} for n in used]
    return result


def show(result):
    print(f"\nQ: {result['question']}\n{result['answer']}")
    for s in result["sources"]:
        print(f"   [{s['n']}] {s['cite']}")


# ---------- evaluation ----------
def evaluate(index, questions, off_topic, answer_fn=None, k=5):
    """
    questions: [(question, regex)] or [(question, regex, answer_regex)].
      A chunk counts as relevant when `regex` matches it. The answer is checked against
      `answer_regex` when given, otherwise against the same regex.
    off_topic: questions the documents cannot answer; the right behaviour is to refuse.
    """
    answer_fn = answer_fn or (lambda q: answer(index, q))
    report = {"n_questions": len(questions), "n_off_topic": len(off_topic)}
    fact = {q[0]: q[-1] for q in questions}
    questions = [(q[0], q[1]) for q in questions]
    for q, pattern in questions:
        if not any(re.search(pattern, c.text, re.I) for c in index.chunks):
            raise ValueError(f"Bad test case, nothing matches: {q}")
    for mode in ("bm25", "lsa", "hybrid"):
        ranks = []
        for q, pattern in questions:
            hits = index.search(q, k, mode)
            ranks.append(next((i for i, (c, _) in enumerate(hits, 1)
                               if re.search(pattern, c.text, re.I)), 0))
        report[mode] = {"hit@1": round(np.mean([r == 1 for r in ranks]), 3),
                        f"hit@{k}": round(np.mean([r > 0 for r in ranks]), 3),
                        "mrr": round(np.mean([1 / r if r else 0 for r in ranks]), 3)}
    rows = []
    for q, pattern in questions:
        r = answer_fn(q)
        rows.append({"question": q, "answered": r["found"],
                     "answer_has_fact": bool(re.search(fact[q], r["answer"], re.I))})
    report["answered"] = round(np.mean([r["answered"] for r in rows]), 3)
    report["answer_has_fact"] = round(np.mean([r["answer_has_fact"] for r in rows]), 3)
    refused = [not answer_fn(q)["found"] for q in off_topic]
    report["off_topic_refused"] = round(np.mean(refused), 3) if refused else None
    report["misses"] = [r["question"] for r in rows if not r["answer_has_fact"]]
    report["off_topic_answered"] = [q for q, ok in zip(off_topic, refused) if not ok]
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2))
    return report
