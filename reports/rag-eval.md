# RAG Evaluation

- Generated at: `2026-12-16T15:36:03+00:00`
- LLM provider: `ollama`
- LLM model: `qwen2.5:3b`

## Automatic metrics

| Metric | Value |
|---|---|
| num_questions | 10 |
| errors | 1 |
| abstention_accuracy | 0.5000 |
| citation_precision | 0.8333 |
| citation_recall | 0.3846 |
| sources_coverage | 0.6154 |
| latency_ms_mean | 76209.8360 |
| latency_ms_p95 | 303483.0320 |

## Manual review table

Rate answer relevance and faithfulness from 1 (poor) to 5 (excellent).

| ID | Answerable | Abstained | Relevance (1-5) | Faithfulness (1-5) | Question |
|---|---|---|---|---|---|
| r001 | True | False |  |  | How does the system detect anomalies from active measurements? |
| r002 | True | False |  |  | What does RLP mean among the triage outcomes? |
| r003 | True | False |  |  | How is frame lag measured in the Pong experiment? |
| r004 | True | False |  |  | How do Cloud and Edge gaming compare under asymmetric latency? |
| r005 | True | False |  |  | How was the network anomaly method evaluated without ground truth? |
| u001 | False | False |  |  | What is the recommended first-line treatment for type 2 diabetes? ⚠ Could not communicate with Ollama. Check that Ollama is running and the model is available. |
| u002 | False | False |  |  | Who won the 2022 FIFA World Cup final? |
| u003 | False | False |  |  | What is the boiling point of mercury at standard pressure? |
| u004 | False | False |  |  | How does the Rust borrow checker prevent use-after-free errors? |
| u005 | False | False |  |  | What is the current stock price of Nvidia? |
