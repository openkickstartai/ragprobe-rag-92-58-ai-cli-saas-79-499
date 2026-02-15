# RAGProbe

**Catch RAG retrieval quality regressions before your users do.**

When you upgrade an embedding model, re-chunk documents, or swap vector DBs, retrieval recall can silently drop from 92% → 58%. Your chatbot starts hallucinating. Users notice before you do.

RAGProbe is a CLI quality gate that runs retrieval benchmarks against golden query sets and blocks deployments when metrics regress.

## 🚀 Quick Start

```bash
pip install -r requirements.txt

# 1. Generate sample test suite
python ragprobe.py init

# 2. Run benchmark
python ragprobe.py bench

# 3. Save baseline
python ragprobe.py bench --save-baseline baseline.json

# 4. Edit ragprobe.yaml (simulate change), then gate
python ragprobe.py gate --baseline baseline.json --min-recall 0.8
```

Exit code `1` = regression detected → blocks your CI pipeline.

## 📊 Why Pay for RAGProbe?

Every RAG system degrades silently. Embedding model updates, document re-indexing, chunking changes — any of these can tank recall. You find out when support tickets spike. RAGProbe catches it in CI, before production.

**Free CLI saves you from one bad deploy. Pro saves you every week, automatically.**

## 💰 Pricing

| Feature | Free CLI | Pro $79/mo | Enterprise $499/mo |
|---|---|---|---|
| Recall, Precision, MRR, NDCG | ✅ | ✅ | ✅ |
| Baseline comparison | ✅ | ✅ | ✅ |
| CI/CD quality gate | ✅ | ✅ | ✅ |
| Golden queries | 50 max | Unlimited | Unlimited |
| Live retriever adapters (Pinecone, Qdrant, Weaviate, Chroma) | — | ✅ | ✅ |
| Embedding drift detection | — | ✅ | ✅ |
| Duplicate / stale document detection | — | ✅ | ✅ |
| Historical trend dashboard (SaaS) | — | ✅ | ✅ |
| Slack / PagerDuty alerts | — | ✅ | ✅ |
| Statistical significance (paired t-test, bootstrap) | — | ✅ | ✅ |
| GitHub PR comment with diff table | — | ✅ | ✅ |
| A/B retriever comparison | — | — | ✅ |
| SSO, audit trail, SOC2 report | — | — | ✅ |
| Dedicated support + SLA | — | — | ✅ |

## 🔧 Config Format (`ragprobe.yaml`)

```yaml
k: 5
test_cases:
  - query: "How to reset password"
    relevant: ["doc-auth-01", "doc-auth-02"]
    retrieved: ["doc-auth-01", "doc-faq-03", "doc-auth-02", "doc-misc-01", "doc-x"]
```

`relevant` = ground-truth doc IDs. `retrieved` = what your retriever actually returned (ordered).

For **live mode** (Pro), RAGProbe queries your vector DB directly — no need to paste results.

## GitHub Actions

```yaml
- run: |
    pip install click rich pyyaml
    python ragprobe.py gate -b baseline.json --min-recall 0.85
```

## License

MIT (CLI core) — Pro/Enterprise features require a license key.
