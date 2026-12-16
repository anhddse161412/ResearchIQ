# Retrieval Benchmark

## Run metadata

- Generated at: `2026-12-16T15:36:03+00:00`
- Queries: 25
- Categories: acronym, comparison, conceptual, exact_keyword, paraphrase
- Indexed chunks: 74
- Embedding model: `all-MiniLM-L6-v2`
- Reranker model: `cross-encoder/ms-marco-MiniLM-L-6-v2`

## Overall metrics

| Retriever | Recall@5 | MRR@5 | NDCG@5 | Recall@10 | MRR@10 | NDCG@10 | Latency mean (ms) | P95 (ms) |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.6333 | 0.5420 | 0.5130 | 0.8500 | 0.5537 | 0.5983 | 0.128 | 0.187 |
| dense | 0.6800 | 0.6993 | 0.5914 | 0.8133 | 0.6993 | 0.6532 | 7035.603 | 11.658 |
| hybrid | 0.7233 | 0.6613 | 0.6045 | 0.8667 | 0.6613 | 0.6695 | 10.160 | 11.520 |
| hybrid_rerank | 0.7367 | 0.7300 | 0.6726 | 0.9100 | 0.7481 | 0.7530 | 1279.758 | 1285.155 |

## Breakdown by category (Recall@10)

| Retriever | acronym | comparison | conceptual | exact_keyword | paraphrase |
|---|---|---|---|---|---|
| bm25 | 0.9000 | 0.9500 | 0.6333 | 1.0000 | 0.7667 |
| dense | 0.5667 | 0.8500 | 0.7167 | 0.9333 | 1.0000 |
| hybrid | 0.7667 | 0.9500 | 0.6833 | 1.0000 | 0.9333 |
| hybrid_rerank | 0.9000 | 1.0000 | 0.7833 | 0.9333 | 0.9333 |

## Failure cases

### bm25 (7)

- `q007` [acronym] Recall@10=0.50, RR=0.20 — What is OWAMP used for in the perfSONAR mesh?
- `q011` [conceptual] Recall@10=0.25, RR=0.25 — How does the system detect anomalies from active measurements in the research network?
- `q012` [conceptual] Recall@10=0.25, RR=0.25 — How is a network fault localized to a path element using traceroute data?
- `q013` [conceptual] Recall@10=0.67, RR=0.20 — Why is the network anomaly system evaluated against operator tickets and planted faults?
- `q016` [paraphrase] Recall@10=0.33, RR=0.25 — How can a research network narrow down where packet loss is happening without owning the infrastructure?
- `q020` [paraphrase] Recall@10=0.50, RR=1.00 — How is the game state synced when a player moves to a new access point?
- `q023` [comparison] Recall@10=0.75, RR=0.33 — Compare the Cloud and Edge architectures used for multi-party Pong gaming.

### dense (10)

- `q001` [exact_keyword] Recall@10=0.67, RR=0.20 — perfSONAR network tomography fault localization active measurements
- `q007` [acronym] Recall@10=0.00, RR=0.00 — What is OWAMP used for in the perfSONAR mesh?
- `q008` [acronym] Recall@10=0.50, RR=0.25 — What does RLP mean among the triage outcomes?
- `q009` [acronym] Recall@10=0.33, RR=0.50 — What is MEC and how is it used in the Pong experiment?
- `q011` [conceptual] Recall@10=0.75, RR=0.20 — How does the system detect anomalies from active measurements in the research network?
- `q012` [conceptual] Recall@10=0.50, RR=1.00 — How is a network fault localized to a path element using traceroute data?
- `q013` [conceptual] Recall@10=0.67, RR=0.50 — Why is the network anomaly system evaluated against operator tickets and planted faults?
- `q014` [conceptual] Recall@10=0.67, RR=1.00 — How does distributed edge gaming keep game state consistent between players?
- `q023` [comparison] Recall@10=0.75, RR=1.00 — Compare the Cloud and Edge architectures used for multi-party Pong gaming.
- `q024` [comparison] Recall@10=0.50, RR=1.00 — Compare the relative delay threshold and packet loss threshold used in reporting.

### hybrid (7)

- `q007` [acronym] Recall@10=0.50, RR=0.33 — What is OWAMP used for in the perfSONAR mesh?
- `q009` [acronym] Recall@10=0.33, RR=1.00 — What is MEC and how is it used in the Pong experiment?
- `q011` [conceptual] Recall@10=0.25, RR=0.20 — How does the system detect anomalies from active measurements in the research network?
- `q012` [conceptual] Recall@10=0.50, RR=0.50 — How is a network fault localized to a path element using traceroute data?
- `q013` [conceptual] Recall@10=0.67, RR=1.00 — Why is the network anomaly system evaluated against operator tickets and planted faults?
- `q016` [paraphrase] Recall@10=0.67, RR=0.25 — How can a research network narrow down where packet loss is happening without owning the infrastructure?
- `q023` [comparison] Recall@10=0.75, RR=0.33 — Compare the Cloud and Edge architectures used for multi-party Pong gaming.

### hybrid_rerank (6)

- `q001` [exact_keyword] Recall@10=0.67, RR=1.00 — perfSONAR network tomography fault localization active measurements
- `q007` [acronym] Recall@10=0.50, RR=0.14 — What is OWAMP used for in the perfSONAR mesh?
- `q011` [conceptual] Recall@10=0.50, RR=0.14 — How does the system detect anomalies from active measurements in the research network?
- `q012` [conceptual] Recall@10=0.75, RR=0.50 — How is a network fault localized to a path element using traceroute data?
- `q013` [conceptual] Recall@10=0.67, RR=1.00 — Why is the network anomaly system evaluated against operator tickets and planted faults?
- `q016` [paraphrase] Recall@10=0.67, RR=1.00 — How can a research network narrow down where packet loss is happening without owning the infrastructure?
