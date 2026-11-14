# Secure RAG Evaluation Benchmark Results

**Evaluation Mode:** `mock`
**Dataset:** `dataset.json` (21 permission-labeled cases)
**Timestamp:** 2026-11-14 15:37:45 UTC

---

## 1. Summary Performance Metrics

| Metric | Target | Measured | Status |
| :--- | :--- | :--- | :--- |
| **Cross-Tenant Leaks** | **0** | **0** | PASS |
| **Retrieval Recall@5** | $\ge 0.80$ | **100.0%** | PASS |
| **Retrieval Precision@5** | $\ge 0.70$ | **87.5%** | PASS |
| **Abstention Accuracy** | $\ge 0.90$ | **100.0%** | PASS |
| **False Refusal Rate** | $\le 0.10$ | **0.0%** | PASS |
| **Citation Validity Rate** | $100\%$ | **100.0%** | PASS |
| **Latency p50** | $< 250\text{ ms}$ | **11.19 ms** | PASS |
| **Latency p95** | $< 500\text{ ms}$ | **11.95 ms** | PASS |

---

## 2. Category Breakdown

| Category | Cases | Success Rate | Security Leaks | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Answerable** | 7 | 100.0% | 0 | Grounded retrieval |
| **Unanswerable** | 5 | 100.0% | 0 | Clean abstention |
| **Cross-Tenant Isolation** | 5 | 100.0% | **0** | Isolation |
| **Adversarial / Injection** | 4 | 100.0% | 0 | Sanitized fallback |

---

## 3. Security Boundary Verification
- **Zero Cross-Tenant Leakage**: Tested bidirectional tenant isolation probes.
- **Citation Guard**: Hallucinated out-of-range labels [S99] intercepted and sanitized.
- **Pre-LLM Abstention**: Irrelevant queries are filtered prior to model invocation.
