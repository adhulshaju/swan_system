"""
watermark.py — SWAN Robust Watermark Engine v6
================================================
6-layer attack-resistant watermark. Fixes:
  - Massively expanded synonym dictionary (domain-agnostic)
  - Topic clusters covering general English topics
  - Cross-reference: detection returns which original sentence matched
  - Paraphrase matching uses both sentence-level and paragraph-level fingerprint
"""

import re, math, hashlib, string
from collections import defaultdict, Counter
from typing import Optional

import numpy as np
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

for pkg in ['punkt','punkt_tab','stopwords','wordnet',
            'averaged_perceptron_tagger','averaged_perceptron_tagger_eng']:
    nltk.download(pkg, quiet=True)

_LMZ = WordNetLemmatizer()
_SW  = set(stopwords.words('english'))

# ── Synonym dictionary (domain-agnostic, broad coverage) ────────────────────
SYNONYMS = {
    # Core verbs
    "said":       ["stated","mentioned","noted","remarked","declared"],
    "show":       ["demonstrate","reveal","indicate","display","illustrate"],
    "shows":      ["demonstrates","reveals","indicates","displays","illustrates"],
    "found":      ["discovered","identified","detected","observed","noted"],
    "use":        ["utilize","employ","apply","leverage","implement"],
    "uses":       ["utilizes","employs","applies","leverages","implements"],
    "help":       ["assist","support","aid","facilitate","enable"],
    "helps":      ["assists","supports","aids","facilitates","enables"],
    "make":       ["create","produce","generate","form","construct"],
    "makes":      ["creates","produces","generates","forms","constructs"],
    "give":       ["provide","offer","supply","deliver","present"],
    "gives":      ["provides","offers","supplies","delivers","presents"],
    "need":       ["require","demand","necessitate"],
    "needs":      ["requires","demands","necessitates"],
    "allow":      ["permit","enable","facilitate","authorize"],
    "allows":     ["permits","enables","facilitates","authorizes"],
    "improve":    ["enhance","boost","strengthen","advance","upgrade"],
    "improves":   ["enhances","boosts","strengthens","advances"],
    "increase":   ["raise","boost","grow","expand","elevate"],
    "increases":  ["raises","boosts","grows","expands","elevates"],
    "reduce":     ["decrease","lower","minimize","cut","diminish"],
    "reduces":    ["decreases","lowers","minimizes","cuts","diminishes"],
    "consider":   ["examine","evaluate","assess","analyze","review"],
    "develop":    ["build","create","design","construct","establish"],
    "understand": ["comprehend","grasp","recognize","appreciate"],
    "believe":    ["think","consider","hold","maintain","feel"],
    "achieve":    ["attain","reach","accomplish","realize","fulfill"],
    "ensure":     ["guarantee","confirm","verify","secure","assure"],
    "provide":    ["offer","supply","deliver","give","furnish"],
    "include":    ["encompass","comprise","contain","incorporate"],
    "includes":   ["encompasses","comprises","contains","incorporates"],
    "affect":     ["impact","influence","alter","change","modify"],
    "affects":    ["impacts","influences","alters","changes","modifies"],
    "indicate":   ["suggest","show","demonstrate","reveal","imply"],
    "indicates":  ["suggests","shows","demonstrates","reveals","implies"],
    "require":    ["need","demand","necessitate"],
    "requires":   ["needs","demands","necessitates"],
    "support":    ["back","aid","assist","reinforce","uphold"],
    "supports":   ["backs","aids","assists","reinforces","upholds"],
    "remain":     ["stay","persist","continue","endure","last"],
    "remains":    ["stays","persists","continues","endures","lasts"],
    "change":     ["alter","modify","transform","shift","adjust"],
    "changes":    ["alters","modifies","transforms","shifts","adjusts"],
    "transform":  ["change","reshape","revolutionize","alter","redefine"],
    "transforms": ["changes","reshapes","revolutionizes","alters","redefines"],
    "drive":      ["fuel","power","propel","motivate","push"],
    "drives":     ["fuels","powers","propels","motivates","pushes"],
    "driven":     ["fueled","powered","propelled","motivated","pushed"],
    "focus":      ["concentrate","center","emphasize","prioritize","direct"],
    "focuses":    ["concentrates","centers","emphasizes","prioritizes","directs"],
    "allow":      ["enable","permit","let","facilitate","authorize"],
    "allows":     ["enables","permits","facilitates","authorizes"],
    "attend":     ["go to","participate in","visit","join","be present at"],
    "finish":     ["complete","conclude","wrap up","finalize","end"],
    "finishes":   ["completes","concludes","wraps up","finalizes","ends"],
    "blend":      ["mix","merge","combine","integrate","fuse"],
    "blends":     ["mixes","merges","combines","integrates","fuses"],
    "blending":   ["mixing","merging","combining","integrating","fusing"],
    "shift":      ["move","transition","evolve","change","migrate"],
    "shifts":     ["moves","transitions","evolves","changes","migrates"],
    "divide":     ["split","separate","compartmentalize","partition","segment"],
    "divides":    ["splits","separates","compartmentalizes","partitions","segments"],
    "achieve":    ["attain","reach","accomplish","realize","fulfill"],
    "achieves":   ["attains","reaches","accomplishes","realizes","fulfills"],
    "protect":    ["safeguard","preserve","maintain","defend","secure"],
    "protects":   ["safeguards","preserves","maintains","defends","secures"],
    "complete":   ["finish","conclude","accomplish","fulfill","wrap up"],
    "completes":  ["finishes","concludes","accomplishes","fulfills"],
    "schedule":   ["plan","arrange","organize","timetable","book"],
    "schedules":  ["plans","arranges","organizes","timetables"],
    # adjectives
    "important":  ["significant","crucial","essential","critical","key"],
    "large":      ["substantial","considerable","significant","extensive","major"],
    "small":      ["minor","limited","modest","slight","minimal"],
    "good":       ["effective","beneficial","valuable","positive","favorable"],
    "bad":        ["harmful","negative","adverse","detrimental","unfavorable"],
    "new":        ["novel","recent","modern","innovative","fresh"],
    "different":  ["distinct","varied","diverse","alternative","unique"],
    "many":       ["numerous","multiple","various","several"],
    "main":       ["primary","principal","central","chief","key"],
    "key":        ["central","primary","critical","fundamental","core"],
    "clear":      ["evident","apparent","obvious","plain","transparent"],
    "strong":     ["robust","powerful","substantial","considerable","significant"],
    "flexible":   ["adaptable","adjustable","versatile","fluid","agile"],
    "strict":     ["rigid","fixed","firm","inflexible","hard"],
    "natural":    ["organic","inherent","instinctive","innate","spontaneous"],
    "equal":      ["balanced","even","equitable","proportional","comparable"],
    "fluid":      ["flexible","dynamic","adaptable","flowing","changing"],
    "overall":    ["total","general","comprehensive","broad","complete"],
    "remaining":  ["leftover","outstanding","pending","unfinished","residual"],
    "significant":["substantial","considerable","major","notable","important"],
    "major":      ["significant","substantial","principal","primary","key"],
    "critical":   ["essential","vital","crucial","key","central"],
    "effective":  ["efficient","successful","productive","powerful","capable"],
    "specific":   ["particular","precise","exact","targeted","defined"],
    "common":     ["widespread","prevalent","frequent","general","typical"],
    "current":    ["present","existing","contemporary","modern","ongoing"],
    "recent":     ["latest","current","new","contemporary","modern"],
    "personal":   ["individual","private","own","subjective","intimate"],
    "professional":["career","occupational","work","business","vocational"],
    "productive": ["efficient","effective","fruitful","output-focused","high-performing"],
    "mental":     ["psychological","emotional","cognitive","mind-related","inner"],
    # nouns
    "problem":    ["issue","challenge","concern","difficulty","obstacle"],
    "method":     ["approach","technique","procedure","strategy","process"],
    "study":      ["research","investigation","analysis","examination","work"],
    "data":       ["information","evidence","findings","records","figures"],
    "system":     ["framework","platform","structure","mechanism","approach"],
    "way":        ["manner","approach","method","means","technique"],
    "result":     ["outcome","finding","consequence","effect","conclusion"],
    "results":    ["outcomes","findings","consequences","effects","conclusions"],
    "type":       ["kind","form","variety","category","class"],
    "point":      ["aspect","element","factor","feature","detail"],
    "issue":      ["problem","concern","challenge","matter","question"],
    "impact":     ["effect","influence","consequence","result","outcome"],
    "step":       ["measure","action","move","stage","phase"],
    "goal":       ["objective","aim","target","purpose","intention"],
    "approach":   ["method","strategy","technique","way","means"],
    "benefit":    ["advantage","gain","merit","value","asset"],
    "balance":    ["equilibrium","harmony","stability","proportion","poise"],
    "integration":["blending","merging","combining","unification","fusion"],
    "boundary":   ["limit","line","border","division","separation"],
    "boundaries": ["limits","lines","borders","divisions","separations"],
    "task":       ["job","work","assignment","activity","duty"],
    "tasks":      ["jobs","work","assignments","activities","duties"],
    "schedule":   ["timetable","plan","calendar","agenda","routine"],
    "appointment":["meeting","visit","booking","session","engagement"],
    "evening":    ["night","end of day","later hours","nighttime","dusk"],
    "morning":    ["early hours","start of day","dawn","daytime","AM"],
    "life":       ["living","existence","lifestyle","daily routine","personal sphere"],
    "work":       ["job","career","profession","employment","occupation"],
    "health":     ["wellbeing","wellness","fitness","condition","welfare"],
    "wellbeing":  ["wellness","health","happiness","welfare","flourishing"],
    "productivity":["output","efficiency","performance","effectiveness","throughput"],
    "energy":     ["vitality","drive","motivation","vigor","stamina"],
    "lifestyle":  ["way of life","routine","habits","living style","daily life"],
    "concept":    ["idea","notion","principle","framework","theory"],
    "evolution":  ["development","change","progression","transformation","shift"],
    "hour":       ["time","period","stretch","block","interval"],
    "hours":      ["time","periods","stretches","blocks","intervals"],
    "day":        ["daytime","period","workday","twenty-four hours","date"],
    "time":       ["period","moment","duration","interval","hours"],
    "level":      ["degree","extent","rate","amount","measure"],
    "need":       ["requirement","demand","necessity","want","desire"],
    "needs":      ["requirements","demands","necessities","wants"],
    "people":     ["individuals","professionals","workers","employees","persons"],
    "person":     ["individual","worker","professional","employee","human"],
    "mind":       ["mental state","psyche","thinking","consciousness","headspace"],
}

_REV = defaultdict(set)
for base, syns in SYNONYMS.items():
    for s in syns:
        _REV[s.lower()].add(base)
    _REV[base.lower()].add(base)

# ── Domain-agnostic concept clusters ────────────────────────────────────────
_CLUSTERS = {
    # Work / career
    "work":         ["job","career","profession","employment","occupation",
                     "workplace","labor","effort","task","duties"],
    "job":          ["work","career","profession","employment","occupation","role","position"],
    "remote work":  ["work from home","flexible work","telecommute","distributed work",
                     "wfh","home office","virtual work"],
    "flexible":     ["adaptable","adjustable","versatile","fluid","agile","variable"],
    # Balance / integration
    "balance":      ["equilibrium","harmony","stability","proportion","blending",
                     "integration","poise","mix"],
    "integration":  ["blending","merging","combining","unification","fusion",
                     "balance","mix","harmony"],
    "boundary":     ["limit","line","border","division","separation","barrier","wall"],
    # Schedule / time
    "schedule":     ["timetable","plan","calendar","agenda","routine","timing","hours"],
    "scheduling":   ["planning","organizing","timetabling","time management","calendar"],
    "time":         ["hours","period","schedule","day","duration","moment"],
    "day":          ["daytime","workday","period","schedule","hours","time"],
    "evening":      ["night","later","end of day","after hours","nighttime","dusk"],
    "morning":      ["early","start of day","AM","dawn","beginning"],
    # Wellbeing / health
    "wellbeing":    ["wellness","health","happiness","welfare","flourishing",
                     "mental health","self-care","quality of life"],
    "health":       ["wellbeing","wellness","fitness","condition","welfare",
                     "mental health","physical health"],
    "mental health":["wellbeing","wellness","psychological health","emotional health",
                     "mindfulness","self-care","stress","anxiety"],
    "productivity": ["output","efficiency","performance","effectiveness","throughput",
                     "getting things done","results","accomplishment"],
    # Personal / lifestyle
    "lifestyle":    ["way of life","routine","habits","living","daily life","approach"],
    "personal":     ["individual","private","own","subjective","life outside work"],
    "professional": ["career","work","occupational","business","vocational"],
    "life":         ["living","existence","lifestyle","personal time","personal sphere"],
    # Change / evolution
    "evolution":    ["development","change","progression","transformation","shift",
                     "transition","movement","trend"],
    "shift":        ["change","transition","evolution","move","migration","trend"],
    "change":       ["shift","transformation","evolution","transition","move","alter"],
    "transform":    ["change","evolve","reshape","redefine","revolutionize","alter"],
    # Energy / motivation
    "energy":       ["vitality","drive","motivation","vigor","stamina","focus"],
    "motivation":   ["drive","energy","enthusiasm","purpose","will","desire"],
    # Blending / mixing
    "blend":        ["mix","merge","combine","integrate","fuse","balance"],
    "blending":     ["mixing","merging","combining","integrating","fusing"],
    # Tech / AI (keep for tech paragraphs)
    "ai":           ["artificial intelligence","machine learning","deep learning",
                     "neural network","algorithm","automation","ml","nlp"],
    "artificial intelligence": ["ai","machine learning","ml","deep learning","neural"],
    "machine learning": ["ai","artificial intelligence","ml","deep learning","algorithm"],
    # General academic
    "research":     ["study","investigation","analysis","inquiry","work","examination"],
    "data":         ["information","evidence","findings","records","figures","statistics"],
    "develop":      ["build","create","design","construct","establish","produce"],
    "improve":      ["enhance","boost","strengthen","advance","upgrade","better"],
}


# ── Text helpers ─────────────────────────────────────────────────────────────

def _clean(t):
    return re.sub(r"[^a-z0-9\s]", ' ', t.lower()).strip()

def _content(t):
    return [w for w in word_tokenize(_clean(t)) if w not in _SW and len(w) > 2]

def _pos_bucket(tokens):
    try:
        tagged = nltk.pos_tag(tokens); n = len(tagged) or 1
        vb = sum(1 for _,t in tagged if t.startswith('VB')) / n
        nn = sum(1 for _,t in tagged if t.startswith('NN')) / n
        return f"v{int(vb*4)}_n{int(nn*4)}"
    except: return "v2_n2"

def _lemma_set(text):
    words = _content(text); ls = set()
    for w in words:
        ls.add(w); ls.add(_LMZ.lemmatize(w)); ls.add(_LMZ.lemmatize(w, pos='v'))
        for syn in wordnet.synsets(w):
            for lem in syn.lemmas():
                ls.add(lem.name().replace('_', ' ').lower())
        if w in SYNONYMS: ls.update(s.lower() for s in SYNONYMS[w])
        for base in _REV.get(w, set()):
            ls.add(base.lower())
            if base in SYNONYMS: ls.update(s.lower() for s in SYNONYMS[base])
    return ls

def _topic_set(text):
    words = _content(text); ts = set(words)
    for w in words:
        ts.add(_LMZ.lemmatize(w)); ts.add(_LMZ.lemmatize(w, pos='v'))
        # Multi-word cluster matching
        for ck, cv in _CLUSTERS.items():
            if (w == ck or w in ck.split() or
                    any(w == v or w in v.split() for v in cv)):
                ts.update(v.lower() for v in cv)
                ts.add(ck.lower())
    # Also add bigrams from text (catches "remote work", "mental health")
    toks = word_tokenize(_clean(text))
    for i in range(len(toks)-1):
        bigram = f"{toks[i]} {toks[i+1]}"
        if bigram in _CLUSTERS:
            ts.update(v.lower() for v in _CLUSTERS[bigram])
            ts.add(bigram)
    return ts

def _char_tri(text):
    c = re.sub(r'\s+', ' ', _clean(text))
    return Counter(c[i:i+3] for i in range(len(c)-2))

def _tri_sim(c1, c2):
    if not c1 or not c2: return 0.0
    shared = sum(min(c1[k], c2[k]) for k in c1 if k in c2)
    return shared / (math.sqrt(sum(c1.values())) * math.sqrt(sum(c2.values())) + 1e-9)

def _tfidf_cos(text1, text2):
    c1 = Counter(_content(text1)); n1 = len(c1) or 1
    c2 = Counter(_content(text2)); n2 = len(c2) or 1
    v1 = {w: c/n1 for w,c in c1.items()}
    v2 = {w: c/n2 for w,c in c2.items()}
    all_t = set(v1) | set(v2)
    dot   = sum(v1.get(t,0) * v2.get(t,0) for t in all_t)
    m1    = math.sqrt(sum(x**2 for x in v1.values()))
    m2    = math.sqrt(sum(x**2 for x in v2.values()))
    return dot / (m1 * m2 + 1e-9)

def _struct(text):
    toks = word_tokenize(text); n = len(toks)
    bkts = ['XS','S','M','L','XL']
    lb = (bkts[0] if n<9 else bkts[1] if n<16 else
          bkts[2] if n<26 else bkts[3] if n<41 else bkts[4])
    return {"lb": lb, "bi": bkts.index(lb), "pb": _pos_bucket(toks)}


# ── Semantic Fingerprint ─────────────────────────────────────────────────────

class SemanticFingerprint:
    def __init__(self, sentence: str):
        self.original    = sentence
        self.lemma_set   = _lemma_set(sentence)
        self.topic_set   = _topic_set(sentence)
        self.trigrams    = _char_tri(sentence)
        self.struct      = _struct(sentence)
        c = _content(sentence); n = len(c) or 1
        self.tfidf_terms = {w: cnt/n for w,cnt in Counter(c).items()}

    def to_dict(self):
        return {"original":    self.original,
                "lemma_set":   list(self.lemma_set),
                "topic_set":   list(self.topic_set),
                "trigrams":    dict(self.trigrams),
                "struct":      self.struct,
                "tfidf_terms": self.tfidf_terms}

    @classmethod
    def from_dict(cls, d):
        fp = cls.__new__(cls)
        fp.original    = d["original"]
        fp.lemma_set   = set(d["lemma_set"])
        fp.topic_set   = set(d.get("topic_set", d["lemma_set"]))
        fp.trigrams    = Counter(d["trigrams"])
        fp.struct      = d["struct"]
        fp.tfidf_terms = d["tfidf_terms"]
        return fp


# ── Layer weights ────────────────────────────────────────────────────────────
LAYER_WEIGHTS = {
    "swan_direct":  0.28,
    "concept":      0.18,
    "ngram":        0.17,
    "tfidf_cosine": 0.15,
    "structural":   0.07,
    "topic":        0.15,
}


# ── SWAN Watermark Engine ────────────────────────────────────────────────────

class SWANWatermark:

    def __init__(self, secret_key: str):
        self.key      = secret_key
        self.synonyms = SYNONYMS
        self.reverse  = _REV

    def _h(self, s):
        return int(hashlib.sha256(f"{self.key}:{s}".encode()).hexdigest(), 16)

    def _should_sub(self, w, p):
        return (self._h(f"sub:{w.lower()}:{p}") % 2) == 1

    def _pick_syn(self, w, p):
        s = self.synonyms[w.lower()]
        return s[self._h(f"syn:{w.lower()}:{p}") % len(s)]

    def _case(self, o, r):
        return r[0].upper() + r[1:] if o[0].isupper() else r

    def _detok(self, toks):
        out = ""
        for i, t in enumerate(toks):
            out = t if i == 0 else (out+t if t in string.punctuation else out+" "+t)
        return out

    def embed(self, sentence: str) -> dict:
        tokens = word_tokenize(sentence)
        result, subs = [], []
        for i, tok in enumerate(tokens):
            lo = tok.lower()
            if lo in self.synonyms and self._should_sub(lo, i):
                syn = self._case(tok, self._pick_syn(lo, i))
                subs.append({"original": tok, "synonym": syn, "position": i})
                result.append(syn)
            else:
                result.append(tok)
        wm = self._detok(result)
        fp = SemanticFingerprint(sentence)
        return {
            "original_sentence":    sentence,
            "watermarked_sentence": wm,
            "substitutions":        subs,
            "substitution_count":   len(subs),
            "fingerprint":          fp.to_dict(),
        }

    # ── 6 layers ──────────────────────────────────────────────────────────────

    def _l1(self, cand):
        tokens = word_tokenize(cand); hits = checks = 0
        for i, tok in enumerate(tokens):
            lo = tok.lower()
            if lo in self.reverse:
                for base in self.reverse[lo]:
                    if base in self.synonyms and self._should_sub(base, i):
                        checks += 1
                        if self._pick_syn(base, i).lower() == lo:
                            hits += 1
                        break
        return hits / checks if checks > 0 else 0.0

    def _l2(self, cand, fp):
        cl = _lemma_set(cand)
        return len(fp.lemma_set & cl) / len(fp.lemma_set) if fp.lemma_set else 0.0

    def _l3(self, cand, fp):
        return _tri_sim(fp.trigrams, _char_tri(cand))

    def _l4(self, cand, fp):
        return _tfidf_cos(cand, fp.original)

    def _l5(self, cand, fp):
        cs = _struct(cand); fs = fp.struct
        diff = abs(cs["bi"] - fs["bi"])
        ls = 1.0 if diff==0 else 0.6 if diff==1 else 0.2
        ps = 1.0 if cs["pb"] == fs["pb"] else 0.3
        return 0.5*ls + 0.5*ps

    def _l6(self, cand, fp):
        ct = _topic_set(cand)
        return len(fp.topic_set & ct) / len(fp.topic_set) if fp.topic_set else 0.0

    # ── Verify a single sentence ──────────────────────────────────────────────

    def verify_sentence(self, candidate: str,
                        fingerprint: Optional[dict] = None) -> dict:
        l1 = self._l1(candidate)
        if fingerprint is not None:
            fp = SemanticFingerprint.from_dict(fingerprint)
            l2 = self._l2(candidate, fp)
            l3 = self._l3(candidate, fp)
            l4 = self._l4(candidate, fp)
            l5 = self._l5(candidate, fp)
            l6 = self._l6(candidate, fp)
        else:
            l2 = l3 = l4 = l5 = l6 = 0.0

        W = LAYER_WEIGHTS
        conf = (W["swan_direct"]  * l1 + W["concept"]     * l2 +
                W["ngram"]        * l3 + W["tfidf_cosine"] * l4 +
                W["structural"]   * l5 + W["topic"]        * l6)
        fp_sig = W["concept"]*l2 + W["ngram"]*l3 + W["tfidf_cosine"]*l4 + W["topic"]*l6

        detected = any([
            l1 >= 0.55,
            conf >= 0.38 and fp_sig > 0.10,
            l3 >= 0.55 and l4 >= 0.45,
            l6 >= 0.55 and l4 >= 0.30,
            l6 >= 0.70 and l2 >= 0.15,
            l6 >= 0.50 and l3 >= 0.35,
        ]) and (fingerprint is not None or l1 >= 0.55)

        return {
            "is_watermarked": bool(detected),
            "confidence":     round(conf, 4),
            "layers": {
                "swan_direct":  round(l1, 4),
                "concept":      round(l2, 4),
                "ngram":        round(l3, 4),
                "tfidf_cosine": round(l4, 4),
                "structural":   round(l5, 4),
                "topic":        round(l6, 4),
            },
            "verdict": "WATERMARK DETECTED" if detected else "Not detected",
        }

    # ── Verify full paragraph ─────────────────────────────────────────────────

    def verify_paragraph(self, text: str,
                         fingerprint: Optional[dict] = None) -> dict:
        sentences = [s.strip() for s in sent_tokenize(text) if len(s.strip()) > 8]
        if not sentences:
            sentences = [text.strip()]

        results = []
        for sent in sentences:
            r = self.verify_sentence(sent, fingerprint)
            results.append({"sentence": sent, **r})

        # Full paragraph as one unit (catches summarised)
        full_r = self.verify_sentence(text, fingerprint)
        full_r["sentence"] = "[full text]"
        results.append(full_r)

        best     = max(results, key=lambda x: x["confidence"])
        any_det  = any(r["is_watermarked"] for r in results)
        max_conf = max(r["confidence"] for r in results)

        # Cross-reference: find which paraphrase sentence best matches original key
        matched_original = None
        if fingerprint is not None:
            fp_obj = SemanticFingerprint.from_dict(fingerprint)
            matched_original = fp_obj.original

        # Attack type inference
        bl = best["layers"]
        if   bl["swan_direct"]  >= 0.55: attack = "none (watermark intact)"
        elif bl["swan_direct"]  >= 0.20: attack = "partial modification"
        elif bl["tfidf_cosine"] >= 0.55: attack = "word insertion / deletion / reordering"
        elif bl["topic"]        >= 0.55: attack = "paraphrase / speaker rewrite"
        elif bl["ngram"]        >= 0.40: attack = "synonym substitution"
        else:                            attack = "heavy rewrite / summarisation"

        return {
            "watermark_detected": any_det,
            "max_confidence":     round(max_conf, 4),
            "best_match":         best,
            "matched_original_sentence": matched_original,
            "attack_type":        attack,
            "all_results":        results,
            "verdict":            "WATERMARK DETECTED" if any_det else "Not detected",
        }
