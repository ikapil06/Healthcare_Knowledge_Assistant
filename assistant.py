"""
Healthcare knowledge retrieval over two textbooks:
  Harrison's Principles of Internal Medicine, 15th edition (2001)
  General Principles of Pharmacology (textbook PDF)

For study and reference lookup. It is not a diagnostic tool, and the edition of Harrison's
supplied with the project is old, so treatment advice must be checked against current guidelines.

Usage:  python assistant.py "How does warfarin work?"
The first run reads about 5,900 pages and takes a few minutes. Later runs load the saved index.
"""
import re
import sys

from rag_core import DATA, answer, cached_index, chunk_pages, read_pdf, show

HARRISON, PHARMA = "Harrison's 15th ed.", "Pharmacology"
NOTE = ("For reference only, not medical advice. The Harrison's text is the 15th edition (2001), so check doses and "
        "treatment choices against current guidelines.")
URGENT = re.compile(r"\b(i|i'm|my (mother|father|wife|husband|son|daughter|child|baby|friend))\b.*\b(chest pain|can.?t breathe|cannot breathe|"
                    r"unconscious|overdos\w*|severe bleeding|stroke|suicid\w*|seizure|collapsed?)\b", re.I)
URGENT_REPLY = ("This could be an emergency. Call your local emergency number now (112 in India) or go to the nearest "
                "emergency department. This tool only looks up textbooks and cannot assess anyone.")
DRUG = re.compile(r"\b(drugs?|dose|dosage|pharmacokinetic\w*|mechanism of action|adverse effects?|side effects?|half-?life|"
                  r"agonists?|antagonists?|receptors?|metaboli[sz]\w*|bioavailability|interactions?)\b", re.I)


def harrison_chapters(path):
    """Harrison's chapters are numbered 1 to 398 in order, which separates real titles from numbered references."""
    chapters, last, title = [], 0, ""
    for number, text in read_pdf(path, first=29):
        body = []
        for line in text.splitlines():
            found = re.match(r"^\s*(\d{1,3})\.\s+([A-Z][A-Z ,'()/:;-]{6,})", line)
            if found and last < int(found[1]) <= last + 6:
                if body:
                    chapters.append((title, number, "\n".join(body)))
                last, body = int(found[1]), []
                title = f"Ch.{last} {found[2].split(' - ')[0].strip(' -').title()}"[:80]
            else:
                body.append(line)
        chapters.append((title, number, "\n".join(body)))
    return chapters


def build():
    harrison = next(p for p in DATA.glob("*.pdf") if p.name.startswith("Harrison"))
    pharma = next(p for p in DATA.glob("*.pdf") if p.name.startswith("GENERAL"))
    chunks = []
    for title, number, text in harrison_chapters(harrison):
        for c in chunk_pages([(number, text)], HARRISON, size=190, overlap=40):
            c.section = title
            chunks.append(c)
    # headings in the pharmacology PDF are not reliable after extraction, so only pages are cited
    chunks += chunk_pages(read_pdf(pharma, first=12, last=770), PHARMA, size=190, overlap=40)
    # drop index and reference pages: mostly numbers, commas and names
    keep = lambda c: sum(ch.isdigit() or ch in ",;" for ch in c.text) / len(c.text) < 0.09
    return [c for c in chunks if keep(c)]


INDEX = cached_index("medical", build)


def respond(question):
    if URGENT.search(question):
        return {"question": question, "found": False, "mode": "safety", "answer": URGENT_REPLY, "sources": []}
    result = answer(INDEX, question, k=6, min_coverage=0.6)
    if result["found"] and DRUG.search(question):               # make sure the pharmacology book is heard
        extra = answer(INDEX, question, k=3, limit=2, min_coverage=0.6, where=lambda c: c.source == PHARMA)
        books = {s["cite"].split(",")[0] for s in result["sources"]}
        if extra["found"] and PHARMA not in books and extra["mode"] == "extractive":
            shift = max(s["n"] for s in result["sources"])
            lines = re.sub(r"\[(\d+)\]", lambda m: f"[{int(m[1]) + shift}]", extra["answer"])
            result["answer"] += "\n" + lines
            result["sources"] += [{**s, "n": s["n"] + shift} for s in extra["sources"]]
    if result["found"]:
        result["answer"] += f"\n\n{NOTE}"
    return result


EXAMPLES = ["What is first-pass metabolism?", "How does warfarin work?",
            "What are the clinical features of iron-deficiency anemia?",
            "How is bacterial meningitis diagnosed?"]

if __name__ == "__main__":
    for q in sys.argv[1:] or EXAMPLES:
        show(respond(q))
