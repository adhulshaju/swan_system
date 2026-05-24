# SWAN Watermarking System

Multi-model text watermarking with ensemble key sentence detection and
6-layer attack-resistant watermark verification.

## Quick Start

```bash
# 1. Install core dependencies
pip install flask numpy scikit-learn nltk

# 2. Run
python app.py

# 3. Open browser at http://127.0.0.1:5000
```

## Project Structure

```
swan_system/
├── app.py           Flask web server + API routes
├── detector.py      Multi-model ensemble sentence detector (6 models)
├── watermark.py     SWAN watermark embed + 6-layer verification
├── requirements.txt Python dependencies
├── templates/
│   ├── base.html    Shared nav + dark UI styles
│   ├── index.html   Watermark page (input, model selection, output)
│   └── detect.html  Detection page (5-layer result breakdown)
└── README.md
```

## Pages

| URL | Purpose |
|---|---|
| `http://localhost:5000/` | Watermark a paragraph, choose models, view key sentence |
| `http://localhost:5000/detect` | Check any text for watermark |

## Detection Models

| Model | Type | Download needed |
|---|---|---|
| TF-IDF Centroid | Cosine similarity to document centroid | No |
| TF-IDF TextRank | PageRank on sentence similarity graph | No |
| LexRank | IDF-modified cosine + degree centrality | No |
| BM25 | Okapi BM25 relevance scoring | No |
| Sentence Transformers | Neural semantic embeddings | Yes (~90 MB) |
| spaCy NER | Named-entity + dependency weighting | Yes (~15 MB) |

## Ensemble Formula

```
final_score[i] = Σ_m (w_m × norm(model_m_score[i]))
               + 0.10 × position_score[i]
               + 0.05 × length_score[i]
```

Active model weights are re-normalized to sum to 0.85.

## Watermark: 6-Layer Detection

| Layer | Signal | Attack resisted |
|---|---|---|
| L1 SWAN Direct (28%) | Position-exact synonym match | Word deletion/insertion |
| L2 Concept Recall (20%) | WordNet lemma bag recall | Synonym substitution |
| L3 Char N-gram (18%) | Char-trigram fingerprint | Word-level synonym swap |
| L4 TF-IDF Cosine (14%) | Term vector similarity | Reordering, insertion |
| L5 Structural (8%) | Length + POS bucket | All (coarse) |
| L6 Topic Recall (12%) | Semantic topic cluster | Full paraphrase, speaker rewrite |

Detection fires if ANY rule matches:
- R1: L1 ≥ 0.55 (direct SWAN synonym hit)
- R2: combined ≥ 0.38 and fingerprint layers > 0.10
- R3: L3 ≥ 0.55 and L4 ≥ 0.45 (n-gram + tfidf)
- R4: L6 ≥ 0.60 and L4 ≥ 0.35 (topic + tfidf, full paraphrase)
- R5: L6 ≥ 0.75 and L2 ≥ 0.20 (topic dominant, speaker rewrite)
- R6: L6 ≥ 0.50 and L3 ≥ 0.40 (topic + ngram, back-translation)

## Optional Neural Models

### Sentence Transformers
```bash
pip install sentence-transformers
# Model downloads automatically on first use (~90 MB)
```

### spaCy NER
```bash
pip install spacy
python -m spacy download en_core_web_sm
```

After installing, the model cards in the UI activate automatically.

## API Endpoints

| Method | URL | Description |
|---|---|---|
| POST | `/api/watermark` | Embed watermark, get analysis |
| POST | `/api/detect` | Verify watermark in text |
| GET | `/api/models` | List models and status |
| POST | `/api/load_model` | Load a neural model at runtime |
| GET | `/api/fp_status?key=...` | Check if fingerprint is stored |

### Example: Watermark
```bash
curl -X POST http://localhost:5000/api/watermark \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Your paragraph here...",
    "secret_key": "my-secret",
    "active_models": ["tfidf_centroid","tfidf_textrank","lexrank","bm25"]
  }'
```

### Example: Detect
```bash
curl -X POST http://localhost:5000/api/detect \
  -H "Content-Type: application/json" \
  -d '{"text": "Suspected text here...", "secret_key": "my-secret"}'
```
