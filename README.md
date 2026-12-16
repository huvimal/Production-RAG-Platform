# RAG over PDF files

Upload a PDF, ask a question in Vietnamese, and compare three ways of finding the right passages.

| Strategy | How it searches |
| --- | --- |
| Simple | Embeddings (`all-MiniLM-L6-v2`) in ChromaDB |
| Hybrid | BM25 and embeddings, merged with Reciprocal Rank Fusion |
| Hybrid and reranking | The same, then reordered by a cross-encoder (`ms-marco-MiniLM-L-6-v2`) |

Answers come from Llama 3.3 70B on Groq and are shown next to the passages they used. The interface is built with Gradio.

This was an early learning project. [VietRAG-Bench](https://github.com/huvimal/VietRAG-Bench) is its measured successor, with 100 labelled questions on Vietnam's Labor Code.

## Run it

```bash
pip install -r requirements.txt
echo "GROQ_API_KEY=your-key" > .env
python app.py        # http://127.0.0.1:7860
```

## Files

- `ingest.py`: reads the PDF, splits it into passages and stores the embeddings
- `rag_pipeline.py`: the three strategies and the answer prompt
- `evaluation.py`: scores the strategies with RAGAS on your own questions
- `app.py`: the web page

## Limits

- There are no published accuracy numbers. `evaluation.py` contains two sample questions, which is too few to compare strategies.
- Both models were trained mainly on English, so search in Vietnamese documents is weaker than it could be.
- Scanned PDFs are not supported, because there is no OCR.
- Passages are groups of three lines and do not follow the document's sections.
