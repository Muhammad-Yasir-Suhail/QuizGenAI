import os
import re
import joblib
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix

try:
    import nltk
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    STOPWORDS = set()

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

_AUX_VERBS = {
    "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did",
    "will", "would", "can", "could", "shall", "should",
    "may", "might", "must",
}


def load_race_data(split="train"):
    path = os.path.join(BASE, "data", "raw", f"{split}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)
    df["answer"] = df["answer"].astype(str).str.strip().str.upper()
    df.dropna(subset=["article", "question", "A", "B", "C", "D", "answer"], inplace=True)
    return df.reset_index(drop=True)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text):
    tokens = clean_text(text).split()
    return " ".join(w for w in tokens if w not in STOPWORDS)


def split_sentences(text):
    t = str(text).strip()
    # Normalize missing space after sentence-ending punctuation (e.g. "seawater.Bioluminescence")
    t = re.sub(r"([.!?])(?=[A-Z])", r"\1 ", t)
    sentences = re.split(r"(?<=[.!?])\s+", t)
    return [s.strip() for s in sentences if len(s.strip()) > 0]


def word_overlap_score(text_a, text_b):
    set_a = set(remove_stopwords(text_a).split())
    set_b = set(remove_stopwords(text_b).split())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def extract_candidate_phrases(article, top_n=30):
    cleaned = remove_stopwords(article)
    tokens = cleaned.split()
    freq = Counter(tokens)
    for i in range(len(tokens) - 1):
        bigram = f"{tokens[i]} {tokens[i+1]}"
        freq[bigram] = freq.get(bigram, 0) + 1
    candidates = [t for t, _ in freq.most_common(top_n * 2) if len(t) > 3]
    return candidates[:top_n]


def build_onehot_features(texts, vocabulary=None, max_features=5000):
    if vocabulary is not None:
        vectorizer = CountVectorizer(vocabulary=vocabulary, binary=True, stop_words="english")
        matrix = vectorizer.transform(texts)
    else:
        vectorizer = CountVectorizer(max_features=max_features, binary=True, stop_words="english", min_df=2)
        matrix = vectorizer.fit_transform(texts)
    return matrix, vectorizer.vocabulary_


def fit_tfidf(texts, save_path=None):
    n_docs = len(texts) if texts is not None else 0
    if n_docs < 2:
        min_df = 1
        max_df = 1.0
    else:
        min_df = 2
        max_df = 0.95

    vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words="english",
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
    )
    vectorizer.fit(texts or [])
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(vectorizer, save_path)
    return vectorizer


def load_tfidf(path):
    return joblib.load(path)


def compute_cosine_features(df, vectorizer):
    features = []
    for _, row in df.iterrows():
        art_vec = vectorizer.transform([clean_text(row["article"])])
        q_vec = vectorizer.transform([clean_text(row["question"])])
        for opt in ["A", "B", "C", "D"]:
            opt_vec = vectorizer.transform([clean_text(str(row[opt]))])
            features.append([
                cosine_similarity(art_vec, opt_vec)[0, 0],
                cosine_similarity(q_vec, opt_vec)[0, 0],
                cosine_similarity(art_vec, q_vec)[0, 0],
            ])
    return np.array(features, dtype=np.float32)


def build_full_feature_matrix(texts, cosine_feats, vectorizer):
    X_tfidf = vectorizer.transform(texts)
    X_cos = csr_matrix(cosine_feats)
    return hstack([X_tfidf, X_cos])


def scale_features(X_train, X_val=None, save_path=None):
    scaler = MaxAbsScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val) if X_val is not None else None
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(scaler, save_path)
    return X_train_scaled, X_val_scaled, scaler


WH_TEMPLATES = {
    "what": "What {predicate}?",
    "who": "Who {predicate}?",
    "where": "Where {predicate}?",
    "when": "When {predicate}?",
    "why": "Why {predicate}?",
    "how": "How {predicate}?",
}


def _pick_wh_word(answer_text):
    a = answer_text.lower().strip()
    if re.search(r"\b(when|year|month|day|week|summer|winter|spring|fall|autumn|morning|evening|night|hour|minute|second|first day|first year|last year)\b", a):
        return "when"
    if any(h in a for h in ["man", "woman", "he", "she", "person"]):
        return "who"
    if any(h in a for h in ["city", "country", "island", "ocean"]):
        return "where"
    if any(h in a for h in ["because", "reason", "cause"]):
        return "why"
    if any(h in a for h in ["way", "method", "manner"]):
        return "how"
    return "what"


def _pick_wh_word_from_sentence(sentence):
    s = clean_text(sentence)
    if not s:
        return "what"
    if re.search(r"\b(when|year|month|day|week|summer|winter|spring|fall|autumn|morning|evening|night|hour|minute|second|season|century|decade)\b", s):
        return "when"
    if re.search(r"\b(because|since|so that|reason|cause|therefore|as a result)\b", s):
        return "why"
    if re.search(r"\b(by|through|with|using|via|in a way|method|manner)\b", s):
        return "how"
    if re.search(r"\b(in|on|at|from|to|into|onto|near|inside|outside|across|over|under|between|during)\b", s):
        # Prefer where only if the sentence clearly describes a location.
        if re.search(r"\b(city|country|state|town|village|school|camp|house|room|park|river|sea|ocean|forest|mountain|street|building|place|area)\b", s):
            return "where"
    if re.search(r"\b(man|woman|boy|girl|person|people|writer|teacher|student|friend|he|she|they|we|i)\b", s):
        return "who"
    return "what"


def _strip_intro_clause(sentence):
    sent = re.sub(r"\s+", " ", sentence).strip().rstrip(".")
    if "," in sent:
        prefix = sent.split(",", 1)[0]
        if re.match(r"^(in|on|at|during|after|before|while|because|since|when)\b", prefix, flags=re.IGNORECASE):
            return sent.rsplit(",", 1)[-1].strip()
    return sent


def _make_real_question(sentence, answer, wh_word):
    sent = re.sub(r"\s+", " ", sentence).strip().rstrip(".")
    wh = wh_word.capitalize()

    def _cleanup(text):
        text = re.sub(r"\s+", " ", text).strip()
        text = text.lstrip(",;:- ")
        return text.rstrip(".")

    def _auxiliary_invert(clause):
        clause = _cleanup(clause)
        if not clause:
            return "does the passage discuss"

        subject_aux_match = re.match(r"^(?P<subject>(?:i|we|you|they|he|she|it|the\s+[^,;:.!?]+?|a\s+[^,;:.!?]+?|an\s+[^,;:.!?]+?|[A-Z][^,;:.!?]+?))\s+(?P<aux>is|are|was|were|has|have|had|can|could|will|would|should|do|does|did|may|might|must)\b(?P<rest>.*)$", clause, flags=re.IGNORECASE)
        if subject_aux_match:
            subject = _cleanup(subject_aux_match.group("subject"))
            aux = subject_aux_match.group("aux").lower()
            rest = _cleanup(subject_aux_match.group("rest"))
            if subject and rest:
                return f"{aux} {subject} {rest}".strip()

        aux_match = re.match(r"^(?P<aux>is|are|was|were|has|have|had|can|could|will|would|should|do|does|did|may|might|must)\b(?P<rest>.*)$", clause, flags=re.IGNORECASE)
        if aux_match:
            aux = aux_match.group(1).lower()
            rest = _cleanup(aux_match.group(2))
            return f"{aux} {rest}".strip()

        return f"does {clause}".strip()

    # Pattern-driven rewrites for common RACE sentence forms.
    invite_match = re.search(r"^(?P<subject>.+?)\s+was invited to\s+(?P<rest>.+)$", sent, flags=re.IGNORECASE)
    if invite_match:
        subject = _cleanup(invite_match.group("subject"))
        rest = _cleanup(invite_match.group("rest"))
        if rest:
            return f"What was {subject} invited to {rest}?"

    action_match = re.search(r"^(?P<subject>.+?)\s+(?P<verb>noticed|saw|found|met|helped|called|told|watched|heard)\s+(?P<object>.+)$", sent, flags=re.IGNORECASE)
    if action_match:
        subject = _cleanup(action_match.group("subject"))
        verb = action_match.group("verb").lower()
        obj = _cleanup(action_match.group("object")).split(" who ", 1)[0].split(" that ", 1)[0].split(" which ", 1)[0]
        obj_core = re.sub(r"^(a|an|the)\s+", "", obj, flags=re.IGNORECASE)
        if re.match(r"^(boy|girl|man|woman|person|people|friend|teacher|student|child|children|someone|somebody)\b", obj_core, flags=re.IGNORECASE):
            where_part = ""
            where_match = re.search(r"\b(?:in|on|at|under|over|near|by|beside|behind|in front of|inside|outside)\b.+$", obj_core, flags=re.IGNORECASE)
            if where_match:
                where_part = " " + _cleanup(where_match.group(0))
            return f"Who did {subject} {verb}{where_part}?"
        return f"What did {subject} {verb} {obj_core}?"

    made_match = re.search(r"^(?P<subject>.+?)\s+made\s+(?P<object>.+)$", sent, flags=re.IGNORECASE)
    if made_match:
        subject = _cleanup(made_match.group("subject"))
        obj = _cleanup(made_match.group("object"))
        if subject:
            return f"What made {obj}?" if not obj.lower().startswith(subject.lower()) else f"What made {obj}?"

    if answer and answer.lower() in sent.lower():
        pattern = re.compile(re.escape(answer), re.IGNORECASE)
        parts = pattern.split(sent, maxsplit=1)
        before = _cleanup(parts[0]) if parts else ""
        after = _cleanup(parts[1]) if len(parts) >= 2 else ""

        if before and not after:
            return f"{wh} {before}?"

        if after:
            if before:
                # If the answer occurs at the start, ask about the remainder of the sentence.
                if sent.lower().startswith(answer.lower()):
                    return f"{wh} {_auxiliary_invert(after)}?"

                # If the answer sits in the middle, ask about the surrounding clause.
                left = _cleanup(before)
                if len(left.split()) <= 7:
                    return f"{wh} {_auxiliary_invert(left + ' ' + after)}?"

            return f"{wh} {_auxiliary_invert(after)}?"

    sent = _strip_intro_clause(sent)
    words = sent.split()
    if len(words) > 4:
        return f"{wh} {_auxiliary_invert(sent)}?"
    return f"{wh} does the passage discuss?"


def _build_cloze_from_sentence(sentence, answer):
    sent = sentence.strip()
    if not answer:
        return None
    # find a case-insensitive match of the answer in the sentence
    pattern = re.compile(re.escape(answer), flags=re.IGNORECASE)
    if not pattern.search(sent):
        return None
    # replace only the first occurrence with a blank
    clozed = pattern.sub('____', sent, count=1)
    # cleanup extra spaces and ensure punctuation
    clozed = re.sub(r"\s+", " ", clozed).strip()
    if not clozed.endswith('?'):
        clozed = clozed.rstrip('.') + '?'
    return f"Fill in the blank: {clozed}"


def _should_make_cloze(answer, sentence):
    if not answer or not sentence:
        return False
    try:
        pat = re.compile(re.escape(answer), flags=re.IGNORECASE)
        m = pat.search(sentence)
        if not m:
            return False
        matched = m.group(0).strip()
    except Exception:
        matched = answer

    # Prefer cloze when answer is multi-word
    if len(matched.split()) >= 2:
        return True

    # Prefer cloze for proper nouns (capitalized in sentence)
    if any(w[0].isupper() for w in re.findall(r"\b[A-Za-z0-9]+\b", matched) if w):
        return True

    # Prefer cloze for reasonably long single tokens that are unlikely auxiliaries
    token = re.sub(r"[^A-Za-z0-9]", "", matched)
    if len(token) >= 5 and not re.match(r"^(is|are|was|were|has|have|had|can|could|will|would|should|do|does|did)$", token, flags=re.IGNORECASE):
        return True

    return False


def generate_questions_for_row(row, vectorizer, top_k=3, seed=None):
    article = str(row.get("article", ""))
    source_question = str(row.get("question", "")).strip()
    answer_key = str(row.get("answer", "A"))
    correct_answer = str(row.get(answer_key, "")).strip() if answer_key in row else ""

    # Prefer the curated dataset question when it exists; it is usually cleaner than
    # a heuristic rewrite of the passage, and it keeps sample-based UI flows coherent.
    if source_question:
        questions = [source_question if source_question.endswith("?") else source_question + "?"]
        if top_k <= 1:
            return questions

        # Fall back to generated variants only if more than one question is requested.
        # This preserves diversity without sacrificing the best available question.
        generated_variants = []
    else:
        generated_variants = []

    sentences = split_sentences(article)
    if not sentences:
        return questions if source_question else ["What is the main topic of this passage?"]

    wh = _pick_wh_word(correct_answer) if correct_answer else "what"

    best_sentences = []
    if correct_answer:
        containing = [s for s in sentences if correct_answer.lower() in s.lower()]
        if containing:
            best_sentences = containing[:top_k]
        else:
            try:
                ans_vec = vectorizer.transform([clean_text(correct_answer)])
                scored = []
                for sent in sentences:
                    sv = vectorizer.transform([clean_text(sent)])
                    score = cosine_similarity(sv, ans_vec)[0, 0]
                    scored.append((sent, score))
                scored.sort(key=lambda x: x[1], reverse=True)
                best_sentences = [s for s, _ in scored[:top_k]]
            except Exception:
                best_sentences = sentences[:top_k]
    else:
        best_sentences = sentences[:top_k]

    filtered = [s for s in best_sentences if 5 <= len(s.split()) <= 50]
    if not filtered:
        filtered = best_sentences

    generated = list(questions) if source_question else []
    for s in filtered:
        sentence_wh = _pick_wh_word_from_sentence(s) if not correct_answer or correct_answer.lower() not in s.lower() else wh

        # Decide automatically whether to produce a cloze or WH question.
        produced = None
        if correct_answer and _should_make_cloze(correct_answer, s):
            cloze_q = _build_cloze_from_sentence(s, correct_answer)
            if cloze_q:
                produced = cloze_q

        if produced is None:
            q = _make_real_question(s, correct_answer, sentence_wh)
            produced = q if q.strip().endswith('?') else q.strip() + '?'

        if produced not in generated:
            generated.append(produced)
        if len(generated) >= top_k:
            break

    if generated:
        return generated[:top_k]
    return [f"{wh.capitalize()} does the passage discuss?"]


if __name__ == "__main__":
    print("preprocessing module loaded")
