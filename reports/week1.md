# Week 1: Give the Bot a Memory

## 1. Overview

The objective of Week 1 was to build a Retrieval-Augmented Generation (RAG) system for a DSA tutor. The system retrieves relevant information from a DSA knowledge base and uses it to generate answers grounded in the retrieved material.

## 2. Implementation

### Task 0: LLM API
- Implemented an OpenAI-compatible API client using Groq.
- Added model configuration, input validation and retry handling.
- Verified that the model generates responses to DSA questions.

### Task 1: Corpus and Chunking
- Fetched a corpus containing 164 DSA articles.
- Implemented fixed-size chunking with overlap.
- Implemented section-based splitting, small-section merging and large-section splitting.
- Built a corpus containing 1,125 chunks.

### Task 2: BM25 Retrieval
- Implemented BM25 ranking for keyword-based document retrieval.
- Used term frequency, inverse document frequency and document-length normalisation to rank relevant chunks.

### Task 3: Dense Retrieval
- Implemented embedding-based retrieval using
  `sentence-transformers/all-MiniLM-L6-v2`.
- Converted corpus chunks and queries into embeddings and ranked chunks using similarity.

### Task 4: Evaluation
- Implemented retrieval evaluation metrics, including Recall@K and Mean Reciprocal Rank (MRR).
- Evaluated both BM25 and dense retrieval on the 10-question evaluation set.

### Task 5: RAG and Citations
- Implemented context construction using retrieved chunks.
- Added source formatting and citation extraction.
- Added citation checking to identify missing or invalid citations.
- Connected retrieval with the LLM to generate context-grounded answers.

## 3. Retrieval Evaluation

The corpus contained 1,125 chunks, and evaluation was performed on 10 questions.

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.38 | 0.62 | 0.65 | 0.78 | 0.63 |
| Dense | 0.50 | 0.63 | 0.72 | 0.77 | 0.72 |

Dense retrieval performed better at the top ranks, with higher Recall@1, Recall@5 and MRR. BM25 performed slightly better at Recall@10. This suggests that dense retrieval was more effective at ranking relevant chunks near the top in this evaluation.

## 4. RAG Evaluation

The RAG system was evaluated on my personal benchmark of 10 questions.

- Answers containing at least one citation: 7/10
- Answers citing a nonexistent source: 0/10
- Answers indicating that the information was not found in the notes: 1/10

The comparison with the plain LLM baseline showed that RAG was useful for focused, knowledge-base-grounded answers. However, some questions exposed retrieval and citation-formatting issues, so the results are not uniformly better than the plain LLM baseline.

## 5. Observations and Limitations

- Dense retrieval performed better on several top-ranking metrics, while BM25 had slightly higher Recall@10.
- Some questions were not retrieved successfully, showing that retrieval quality remains an important limitation.
- The evaluation set contains only 10 questions, so the results should be treated as an initial comparison rather than a definitive conclusion.
- Some large chunks remain because certain content blocks cannot be split without breaking their structure.

## 6. Conclusion

Week 1 established the core retrieval and generation pipeline for the DSA tutor. The project now includes corpus preparation, chunking, BM25 and dense retrieval, evaluation metrics, and RAG-based answer generation with citations. The evaluation also helped identify areas for improvement in retrieval quality and citation consistency.
