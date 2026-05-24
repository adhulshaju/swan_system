"""
detector.py — Multi-Model Key Sentence Detector
================================================
Runs multiple local models in parallel, combines their scores
via a weighted ensemble formula to find the most important sentence.

Supported models (all fully local, no internet required after download):
  tfidf_centroid  — TF-IDF cosine to document centroid (always available)
  tfidf_textrank  — TF-IDF + PageRank sentence graph   (always available)
  lexrank         — LexRank IDF-modified cosine + PageRank (always available)
  bm25            — BM25 relevance scoring              (always available)
  sentence_transformer — Neural embeddings (needs: pip install sentence-transformers)
  spacy_ner       — spaCy NER + dependency weighting    (needs: pip install spacy + model)
"""

import re, math, threading
import numpy as np
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Optional

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)


def split_sentences(text):
    return [s.strip() for s in sent_tokenize(text.strip()) if len(s.strip()) > 8]

def preprocess(text, stop_words):
    text = re.sub(r'[^a-z0-9\s]', ' ', text.lower())
    return ' '.join(w for w in word_tokenize(text) if w not in stop_words and len(w) > 2)

def normalize(arr):
    arr = np.asarray(arr, dtype=float)
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn + 1e-9)


# ── Model 1: TF-IDF Centroid ────────────────────────────────────────────────
class TFIDFCentroidModel:
    name = "tfidf_centroid"
    display_name = "TF-IDF Centroid"
    description = "Cosine similarity of each sentence TF-IDF vector to the document centroid."
    requires_download = False

    def __init__(self): self.sw = set(stopwords.words('english'))

    def score(self, sentences):
        if len(sentences) == 1: return np.array([1.0])
        proc = [preprocess(s, self.sw) for s in sentences]
        corpus = proc + [' '.join(proc)]
        try:
            m = TfidfVectorizer(min_df=1).fit_transform(corpus)
            scores = cosine_similarity(m[:-1], m[-1]).flatten()
        except Exception:
            scores = np.ones(len(sentences))
        return normalize(scores)


# ── Model 2: TF-IDF TextRank ────────────────────────────────────────────────
class TFIDFTextRankModel:
    name = "tfidf_textrank"
    display_name = "TF-IDF TextRank"
    description = "Sentence similarity graph with PageRank — finds the most 'connected' sentence."
    requires_download = False

    def __init__(self): self.sw = set(stopwords.words('english'))

    def score(self, sentences):
        n = len(sentences)
        if n == 1: return np.array([1.0])
        proc = [preprocess(s, self.sw) for s in sentences]
        try:
            m = TfidfVectorizer(min_df=1).fit_transform(proc)
            sim = cosine_similarity(m)
        except Exception:
            sim = np.eye(n)
        np.fill_diagonal(sim, 0)
        rs = sim.sum(axis=1, keepdims=True); rs[rs == 0] = 1
        sim /= rs
        scores = np.ones(n) / n
        for _ in range(100):
            ns = 0.15 / n + 0.85 * sim.T.dot(scores)
            if np.linalg.norm(ns - scores) < 1e-6: break
            scores = ns
        return normalize(scores)


# ── Model 3: LexRank ────────────────────────────────────────────────────────
class LexRankModel:
    name = "lexrank"
    display_name = "LexRank"
    description = "IDF-modified cosine similarity graph with degree-centrality PageRank."
    requires_download = False

    def __init__(self): self.sw = set(stopwords.words('english'))

    def _sim_matrix(self, sentences):
        proc = [preprocess(s, self.sw).split() for s in sentences]
        N = len(sentences)
        df = {}
        for sent in proc:
            for w in set(sent): df[w] = df.get(w, 0) + 1
        idf = {w: math.log(N / (df[w] + 1)) + 1 for w in df}

        def vec(tokens):
            tf = {}
            for w in tokens: tf[w] = tf.get(w, 0) + 1
            L = len(tokens) or 1
            return {w: (c / L) * idf.get(w, 1) for w, c in tf.items()}

        vecs = [vec(t) for t in proc]
        sim = np.zeros((N, N))
        for i in range(N):
            for j in range(i, N):
                sh = set(vecs[i]) & set(vecs[j])
                dot = sum(vecs[i][w] * vecs[j][w] for w in sh)
                mi = math.sqrt(sum(v**2 for v in vecs[i].values()))
                mj = math.sqrt(sum(v**2 for v in vecs[j].values()))
                val = dot / (mi * mj) if mi and mj else 0
                sim[i][j] = sim[j][i] = val
        return sim

    def score(self, sentences):
        n = len(sentences)
        if n == 1: return np.array([1.0])
        sim = self._sim_matrix(sentences)
        adj = (sim >= 0.1).astype(float); np.fill_diagonal(adj, 0)
        rs = adj.sum(axis=1, keepdims=True); rs[rs == 0] = 1
        trans = adj / rs
        scores = adj.sum(axis=1); total = scores.sum() or 1; scores /= total
        for _ in range(100):
            ns = 0.15 / n + 0.85 * trans.T.dot(scores)
            if np.linalg.norm(ns - scores) < 1e-6: break
            scores = ns
        return normalize(scores)


# ── Model 4: BM25 ───────────────────────────────────────────────────────────
class BM25Model:
    name = "bm25"
    display_name = "BM25 Relevance"
    description = "BM25 ranking — how well each sentence represents the full document."
    requires_download = False

    def __init__(self): self.sw = set(stopwords.words('english')); self.k1 = 1.5; self.b = 0.75

    def score(self, sentences):
        if len(sentences) == 1: return np.array([1.0])
        proc = [preprocess(s, self.sw).split() for s in sentences]
        all_tokens = [w for s in proc for w in s]
        N = len(sentences)
        avg_len = np.mean([len(s) for s in proc]) or 1
        df = {}
        for sent in proc:
            for w in set(sent): df[w] = df.get(w, 0) + 1
        scores = np.zeros(N)
        for i, sent in enumerate(proc):
            tf_map = {}
            for w in sent: tf_map[w] = tf_map.get(w, 0) + 1
            sc = 0.0
            for w in set(all_tokens):
                if w not in tf_map: continue
                idf = math.log((N - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5) + 1)
                tf = tf_map[w]
                denom = tf + self.k1 * (1 - self.b + self.b * len(sent) / avg_len)
                sc += idf * tf * (self.k1 + 1) / denom
            scores[i] = sc
        return normalize(scores)


# ── Model 5: Sentence Transformers (needs download) ─────────────────────────
class SentenceTransformerModel:
    name = "sentence_transformer"
    display_name = "Sentence Transformers"
    description = "Neural semantic embeddings (all-MiniLM-L6-v2). Download: pip install sentence-transformers"
    requires_download = True
    _model = None
    _lock  = threading.Lock()

    @classmethod
    def load(cls, model_name="all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            with cls._lock:
                if cls._model is None:
                    cls._model = SentenceTransformer(model_name)
            return True
        except Exception as e:
            print(f"[SentenceTransformer] Load failed: {e}"); return False

    def score(self, sentences):
        if self.__class__._model is None: return normalize(np.ones(len(sentences)))
        emb = self.__class__._model.encode(sentences, convert_to_numpy=True)
        doc = emb.mean(axis=0, keepdims=True)
        return normalize(cosine_similarity(emb, doc).flatten())


# ── Model 6: spaCy NER (needs download) ─────────────────────────────────────
class SpacyNERModel:
    name = "spacy_ner"
    display_name = "spaCy NER"
    description = "Named-entity + dependency-tree weighting. Download: pip install spacy && python -m spacy download en_core_web_sm"
    requires_download = True
    _nlp = None

    @classmethod
    def load(cls, model_name="en_core_web_sm"):
        try:
            import spacy; cls._nlp = spacy.load(model_name); return True
        except Exception as e:
            print(f"[SpacyNER] Load failed: {e}"); return False

    def score(self, sentences):
        if self.__class__._nlp is None: return normalize(np.ones(len(sentences)))
        nlp = self.__class__._nlp
        scores = np.array([
            len(d.ents)*2 + sum(1 for t in d if t.dep_=='ROOT')*1.5 + len(list(d.noun_chunks))
            for d in [nlp(s) for s in sentences]], dtype=float)
        return normalize(scores)


# ── Ensemble weights ────────────────────────────────────────────────────────
DEFAULT_WEIGHTS = {
    "tfidf_centroid":       0.20,
    "tfidf_textrank":       0.25,
    "lexrank":              0.25,
    "bm25":                 0.15,
    "sentence_transformer": 0.10,
    "spacy_ner":            0.05,
}

AVAILABLE_MODELS = {
    "tfidf_centroid":       TFIDFCentroidModel,
    "tfidf_textrank":       TFIDFTextRankModel,
    "lexrank":              LexRankModel,
    "bm25":                 BM25Model,
    "sentence_transformer": SentenceTransformerModel,
    "spacy_ner":            SpacyNERModel,
}


class EnsembleDetector:
    """
    Weighted ensemble of multiple sentence importance models.

    Formula:
        final[i] = Σ_m (w_m * norm(model_m[i]))  +  0.10*position[i]  +  0.05*length[i]
        where weights w_m are re-normalized across active models to sum to 0.85.
    """

    def __init__(self, active_models=None, custom_weights=None):
        self.active_models  = active_models or ["tfidf_centroid", "tfidf_textrank", "lexrank", "bm25"]
        self.custom_weights = custom_weights or {}
        self._instances     = {n: AVAILABLE_MODELS[n]() for n in self.active_models if n in AVAILABLE_MODELS}

    def detect(self, text):
        sentences = split_sentences(text)
        if not sentences: return {"error": "No sentences detected."}
        n = len(sentences)
        if n == 1:
            return {"sentences": sentences, "key_sentence": sentences[0], "key_index": 0,
                    "scores": [1.0], "model_scores": {m: [1.0] for m in self.active_models},
                    "weights_used": {}, "errors": {}}

        model_scores, errors = {}, {}
        lock = threading.Lock()

        def run(name, inst):
            try:
                s = inst.score(sentences)
                with lock: model_scores[name] = s.tolist()
            except Exception as e:
                with lock: errors[name] = str(e); model_scores[name] = [1/n]*n

        threads = [threading.Thread(target=run, args=(nm, inst)) for nm, inst in self._instances.items()]
        for t in threads: t.start()
        for t in threads: t.join()

        # Normalize model weights to 0.85 (leaving 0.10 + 0.05 for priors)
        raw = {nm: self.custom_weights.get(nm, DEFAULT_WEIGHTS.get(nm, 0.10)) for nm in self.active_models}
        total = sum(raw.values()) or 1
        weights = {k: v / total * 0.85 for k, v in raw.items()}

        combined = np.zeros(n)
        for nm, w in weights.items():
            combined += w * np.array(model_scores.get(nm, [1/n]*n))

        # Positional prior
        pos = np.full(n, 0.4); pos[0] = 1.0
        if n > 1: pos[-1] = 0.7
        combined += 0.10 * normalize(pos)

        # Length prior
        lens = np.array([len(s.split()) for s in sentences], dtype=float)
        combined += 0.05 * normalize(lens)

        key_index = int(np.argmax(combined))
        return {
            "sentences":    sentences,
            "key_sentence": sentences[key_index],
            "key_index":    key_index,
            "scores":       combined.tolist(),
            "model_scores": model_scores,
            "weights_used": weights,
            "errors":       errors,
        }

    @staticmethod
    def list_models():
        return [{
            "name":              n,
            "display_name":      cls.display_name,
            "description":       cls.description,
            "requires_download": cls.requires_download,
            "weight":            DEFAULT_WEIGHTS.get(n, 0.10),
        } for n, cls in AVAILABLE_MODELS.items()]
