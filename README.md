# AI-Driven Healthcare Knowledge Retrieval System

Healthcare staff and students need fast access to trusted references. This assistant searches two large textbooks and quotes the relevant sentences with book, chapter and page.

## Run

```
pip install -r requirements.txt
python ../setup_data.py "path to the course folder"   (once, for all projects)
python evaluate.py   (the first run reads 5,900 pages)
python assistant.py "How does warfarin work?"
streamlit run app.py
```

## Files

- `assistant.py`: book parsing, safety rule, answers
- `rag_core.py`: PDF reading, search, answers, scoring
- `evaluate.py`: tests
- `app.py`: web page
- `outputs/`: results
- `screenshots/`: the app running
- `Project_Report.docx`: full report

## Results

**Search quality on 14 test questions**

| Search method | Right passage first | Right passage in top 5 | MRR |
|---|---|---|---|
| BM25 | 93% | 100% | 0.95 |
| TF-IDF + SVD | 57% | 86% | 0.70 |
| Both combined | 86% | 100% | 0.93 |

**Answer quality**

| Check | Result |
|---|---|
| Answer contains the expected fact | 93% |
| Unrelated questions refused (4 asked) | 100% |

MRR is 1.00 when the right passage always comes first.
On this small test BM25 alone does slightly better than the combination. The combination is kept because it also helps when a user's words differ from the document.

## Limits

- The test questions were written for this project and used while improving it, so real users will see lower scores than the table shows.
- By default the answer is made of sentences copied from the documents. This cannot invent facts, but it reads less smoothly than an LLM. Setting LLM_API_KEY switches to LLM-written answers from the same passages. That path was tested only against a mock server, not a live model.
- The Harrison's edition is from 2001. Its treatment advice may be out of date, and every answer says so.
- This is a study and reference tool. It does not diagnose.
