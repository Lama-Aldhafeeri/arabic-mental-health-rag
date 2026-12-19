# Arabic Mental Health RAG Chatbot

Research notebooks accompanying the master's thesis *Large Language Models and Retrieval-Augmented Generation-Based Arabic Chatbot for Mental Health*.

- [Architecture I — Baseline RAG](Architecture_I_Arabic_Mental_Health_RAG.ipynb)
- [Architecture II — Sentiment-Aware RAG](Architecture_II_Arabic_Mental_Health_RAG.ipynb)

## Run on Kaggle or Colab

1. Upload either notebook and enable internet access and a GPU runtime.
2. Install dependencies in the first code cell; restart the kernel if necessary.
3. Set the configuration. Optionally point `KB_DIR` at an existing Shifaa index and metadata JSONL. Otherwise the notebook builds the vector database from the public Shifaa dataset.
4. Set `LIMIT_N = 1` and a new `RUN_TAG` for a smoke test, or keep 350 for the complete evaluation. Run all cells after installation.
5. Download the result archive. Do not commit data, results, checkpoints or model weights.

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

Data is downloaded at runtime: [Shifaa](https://huggingface.co/datasets/FreedomIntelligence/Shifaa) for retrieval; [MentalQA](https://github.com/hasanhuz/MentalQA) for evaluation. Follow upstream dataset and model licenses. No datasets, private Drive links, secrets, experiment outputs or model weights are distributed in this repository.

For research only; not a clinical or crisis-response service. The generated answers and sentiment predictions are not clinically validated.
