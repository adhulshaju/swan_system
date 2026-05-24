"""
app.py — Flask Web Application  v2
"""
from flask import Flask, render_template, request, jsonify, session
import json, os, sys, secrets

sys.path.insert(0, os.path.dirname(__file__))
from detector  import EnsembleDetector, AVAILABLE_MODELS
from watermark import SWANWatermark

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

_detector_cache = {}
_wm_cache       = {}

# In-memory fingerprint store keyed by (secret_key + session)
# Structure: { "key:session_id" : { fingerprint_dict } }
_fingerprint_store = {}


def get_detector(active_models, weights=None):
    k = json.dumps(sorted(active_models)) + json.dumps(weights or {})
    if k not in _detector_cache:
        _detector_cache[k] = EnsembleDetector(active_models=active_models,
                                               custom_weights=weights or {})
    return _detector_cache[k]


def get_wm(secret_key):
    if secret_key not in _wm_cache:
        _wm_cache[secret_key] = SWANWatermark(secret_key)
    return _wm_cache[secret_key]


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect')
def detect_page():
    return render_template('detect.html')


@app.route('/api/models')
def api_models():
    models = EnsembleDetector.list_models()
    for m in models:
        if m['name'] == 'sentence_transformer':
            from detector import SentenceTransformerModel
            m['loaded'] = SentenceTransformerModel._model is not None
        elif m['name'] == 'spacy_ner':
            from detector import SpacyNERModel
            m['loaded'] = SpacyNERModel._nlp is not None
        else:
            m['loaded'] = True
    return jsonify(models)


@app.route('/api/load_model', methods=['POST'])
def api_load_model():
    data = request.get_json()
    name = data.get('model_name')
    if name == 'sentence_transformer':
        from detector import SentenceTransformerModel
        ok = SentenceTransformerModel.load(data.get('model_path', 'all-MiniLM-L6-v2'))
        return jsonify({"success": ok})
    elif name == 'spacy_ner':
        from detector import SpacyNERModel
        ok = SpacyNERModel.load(data.get('model_path', 'en_core_web_sm'))
        return jsonify({"success": ok})
    return jsonify({"success": False})


@app.route('/api/watermark', methods=['POST'])
def api_watermark():
    data           = request.get_json()
    text           = data.get('text', '').strip()
    secret_key     = data.get('secret_key', 'default-key')
    active_models  = data.get('active_models', ['tfidf_centroid','tfidf_textrank','lexrank','bm25'])
    custom_weights = data.get('weights', {})

    if not text:
        return jsonify({"error": "No text provided"}), 400

    # Step 1: Detect key sentence
    detector  = get_detector(active_models, custom_weights)
    detection = detector.detect(text)
    if 'error' in detection:
        return jsonify(detection), 400

    # Step 2: Embed watermark + generate fingerprint
    wm  = get_wm(secret_key)
    emb = wm.embed(detection['key_sentence'])

    # Step 3: Store fingerprint server-side keyed by secret_key
    _fingerprint_store[secret_key] = emb['fingerprint']

    # Step 4: Reconstruct paragraph
    sentences = list(detection['sentences'])
    sentences[detection['key_index']] = emb['watermarked_sentence']
    watermarked_paragraph = ' '.join(sentences)

    return jsonify({
        "original_paragraph":       text,
        "watermarked_paragraph":    watermarked_paragraph,
        "sentences":                detection['sentences'],
        "key_index":                detection['key_index'],
        "key_sentence_original":    detection['key_sentence'],
        "key_sentence_watermarked": emb['watermarked_sentence'],
        "scores":                   detection['scores'],
        "model_scores":             detection['model_scores'],
        "weights_used":             detection['weights_used'],
        "substitutions":            emb['substitutions'],
        "substitution_count":       emb['substitution_count'],
        "fingerprint_stored":       True,
        "errors":                   detection.get('errors', {}),
    })


@app.route('/api/detect', methods=['POST'])
def api_detect():
    data       = request.get_json()
    text       = data.get('text', '').strip()
    secret_key = data.get('secret_key', 'default-key')

    if not text:
        return jsonify({"error": "No text provided"}), 400

    wm = get_wm(secret_key)

    # Use stored fingerprint if available (enables deep layers)
    fingerprint = _fingerprint_store.get(secret_key)

    result = wm.verify_paragraph(text, fingerprint=fingerprint)
    result['fingerprint_used'] = fingerprint is not None
    return jsonify(result)


if __name__ == '__main__':
    print("\n SWAN Watermarking System v3 — Attack Resistant")
    print(" Open http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)

@app.route('/api/fp_status')
def api_fp_status():
    key = request.args.get('key', 'default-key')
    return jsonify({"has_fp": key in _fingerprint_store})
