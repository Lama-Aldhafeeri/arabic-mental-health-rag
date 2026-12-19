# Arabic Mental Health RAG Chatbot

Research notebooks accompanying the master's thesis *Large Language Models and Retrieval-Augmented Generation-Based Arabic Chatbot for Mental Health*.

- [Shifaa Vector Database — build once](Shifaa_Vector_Database.ipynb)
- [Architecture I — Baseline RAG](Architecture_I_Arabic_Mental_Health_RAG.ipynb)
- [Architecture II — Sentiment-Aware RAG](Architecture_II_Arabic_Mental_Health_RAG.ipynb)

## Run on Kaggle or Colab

1. Enable internet and GPU. Run **Shifaa_Vector_Database.ipynb** once (install dependencies and restart if necessary). It builds or reuses the Shifaa FAISS index, JSONL metadata and checksum manifest, then exports `shifaa_vector_database.zip`. Existing compatible legacy indexes can also be reused; their provenance is not automatically verified.
2. Use the same database artifact for both Architecture notebooks. In a separate Kaggle/Colab runtime, set `KB_DIR` to the extracted folder (including a private Kaggle Dataset input path), or set `KB_ARCHIVE` to the exported ZIP and `KB_DIR` to an empty writable destination. If the files are already extracted, leave `KB_ARCHIVE=None`.
3. Run the architecture notebooks. Both check file hashes when a manifest is present and log the same Database ID in the checkpoint configuration. Neither re-downloads Shifaa consultations nor rebuilds the FAISS index. E5 remains in each notebook for embedding questions and evaluation.
4. Set `LIMIT_N = 1` and a new `RUN_TAG` for a smoke test, or retain 350 for complete evaluation. Run all remaining cells.
5. Download each result archive. Keep the database and results private; do not commit data, results, checkpoints or model weights.

The baseline uses multilingual E5, Dense MMR, BGE reranking, or Dense + BM25 with RRF. Architecture II classifies the original question with CAMeLBERT-DA, selects the original attached sentiment policy, rewrites the query, embeds and retrieves, then passes both queries, selected evidence, sentiment label, confidence and policy reason to the generator. Policy controls candidate pool size for MMR/reranked (40/30/25), temperature and output length; Hybrid retains its fixed 25+25 candidates. The attached code uses appended Arabic expansion phrases rather than the example prefix in the earlier thesis text. Both default to Aya Expanse 8B, matching the attached code. A separate experimental configuration used 32B; change the model explicitly and use a new run tag if required.

The earlier code evaluated RAGAS on full selected chunks capped at 900 characters, whereas the generator receives chunks trimmed to 550 characters (and context budget). This protocol is retained for comparability; it means RAGAS may see more text than the generator. Retrieval attribution is the unnormalized offline reference–chunk cosine diagnostic described in Chapter 4, and citation evidence tracing records actual generator-provided used-for rationales. The Architecture II notebook also computes LIME and SHAP signed attributions against CAMeLBERT probabilities on the original queries, with a configurable default of 10 questions. The prompt example is valid JSON; invalid generated citation IDs remain in the result records. Checkpoint and metric coverage records are included without additional evaluation scores.

## Evaluation

| Thesis metric | Results column | Summary column |
|---|---|---|
| ROUGE-1 | m_rouge1 | avg_rouge1 |
| ROUGE-2 | m_rouge2 | avg_rouge2 |
| ROUGE-L | m_rougeL | avg_rougeL |
| chrF | m_chrf | avg_chrf |
| BERTScore-F1 | m_bertscore_F1 | avg_bertscore_F1 |
| RAGAS Faithfulness | ragas_faithfulness | avg_ragas_faithfulness |
| RAGAS Answer Relevancy | ragas_answer_relevancy | avg_ragas_answer_relevancy |
| RAGAS Context Precision | ragas_context_precision | avg_ragas_context_precision |
| RAGAS Context Recall | ragas_context_recall | avg_ragas_context_recall |
| Valid Citation Rate | m_valid_citation_rate | avg_valid_citation_rate |
| Embedding-based Retrieval Relevance | m_answer_groundedness | avg_answer_groundedness |
| Embedding-based Citation Relevance | m_citation_correctness | avg_citation_correctness |

Embedding-based relevance is a semantic proxy, not proof of factual support. Missing RAGAS values are not imputed; report metric coverage along with averages.

## Data and models

Shifaa is downloaded only in the database builder; MentalQA is loaded by the experiment notebooks: [Shifaa](https://huggingface.co/datasets/FreedomIntelligence/Shifaa) for retrieval; [MentalQA](https://github.com/hasanhuz/MentalQA) for evaluation. Follow upstream dataset and model licenses. No datasets, private Drive links, secrets, experiment outputs or model weights are distributed in this repository.

For research only; not a clinical or crisis-response service. The generated answers and sentiment predictions are not clinically validated.
