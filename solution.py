import csv, json, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

NUM = r"(?:\d{1,3}(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
SUF = r"(?:\s*(?:тыс(?:яч[аи]?|\.?)?|тыщ\w*|т\.?\s*р\.?|тр\b|млн\.?|миллион\w*|лям\w*|[кk]|руб(?:лей|ля|ль)?|₽|р\.?))?"
PRICE_RE = re.compile(r"(?<![\w])" + NUM + SUF + r"(?!\w)", re.I)
VERTICALS = ("Goods", "Transport", "Realty", "Services")
THRESHOLDS = {"Goods": .50, "Transport": .40, "Realty": .50, "Services": .40}

def read_csv(path):
    df = pd.read_csv(path, dtype={"chat_id": str}, keep_default_na=False)
    df["messages"] = df["payload"].map(json.loads)
    return df

def get_messages(row):
    return row["messages"]

def candidates(row, lexicon, add_gold=False):
    result = []
    for mi, msg in enumerate(get_messages(row)):
        if msg.get("side") is not False:
            continue
        text = str(msg.get("text", ""))
        spans = set()
        for m in PRICE_RE.finditer(text):
            s = m.group().strip()
            if re.search(r"\d", s):
                spans.add((m.start(), m.start()+len(s), s))
        low = text.lower().replace("ё", "е")
        for target in lexicon:
            needle = target.lower().replace("ё", "е")
            start = 0
            while True:
                j = low.find(needle, start)
                if j < 0:
                    break
                left_ok = not needle[0].isalnum() or j == 0 or not low[j-1].isalnum()
                right_ok = not needle[-1].isalnum() or j+len(needle) == len(low) or not low[j+len(needle)].isalnum()
                if left_ok and right_ok:
                    spans.add((j, j+len(target), text[j:j+len(target)]))
                start = j + 1
        if add_gold and row.get("target", "NONE") != "NONE":
            target = row["target"]
            j = low.find(target.lower().replace("ё", "е"))
            if j >= 0:
                spans.add((j, j+len(target), text[j:j+len(target)]))
        for a, b, span in spans:
            ctx = (f"VERT_{row['vertical']} LEFT {text[max(0,a-90):a]} "
                   f"PRICE {span} RIGHT {text[b:b+90]}")
            result.append((ctx, span))
    return result

def amount(span, vertical):
    s = span.lower().replace("\u00a0", " ").replace("ё", "е").strip()
    mult = 1
    if re.search(r"млн|миллион|лям|лимон|мильон|милион", s):
        mult = 1_000_000
    elif re.search(r"тыс|тыщ|тычу|тысяч|т\.?\s*р|тр\b|[кk]\b", s):
        mult = 1_000
    elif "сотк" in s:
        return 100_000
    elif "полтинник" in s:
        return 50_000
    elif "десятку" in s:
        return 10_000
    m = re.search(r"\d[\d \u00a0.,]*", s)
    if not m:
        words = {"миллион":1e6, "лям":1e6, "тысячу":1e3, "тысяча":1e3,
                 "тысяч":1e3, "полтинник":5e4, "сотку":1e5, "десятку":1e4}
        for word, value in words.items():
            if word in s:
                return value
        return None
    raw = m.group().strip().replace(" ", "").replace("\u00a0", "")
    if "," in raw and "." not in raw:
        parts = raw.split(",")
        raw = "".join(parts) if len(parts[-1]) == 3 and len(parts[0]) <= 3 else raw.replace(",", ".")
    elif "." in raw:
        parts = raw.split(".")
        if len(parts[-1]) == 3 and all(len(p) == 3 for p in parts[1:]):
            raw = "".join(parts)
    try:
        value = float(raw) * mult
    except ValueError:
        return None
    if vertical == "Realty" and mult == 1 and value < 1000:
        value *= 1000
    return value

def train_candidates(df, lexicon, training):
    texts, labels, meta = [], [], []
    for _, row in df.iterrows():
        for ctx, span in candidates(row, lexicon, add_gold=training):
            texts.append(ctx)
            labels.append(int(training and row["target"] != "NONE" and span == row["target"]))
            meta.append((row["chat_id"], row["vertical"], span,
                         row.get("target", "NONE")))
    return texts, np.asarray(labels), meta

def main():
    train = read_csv("train.csv")
    val = read_csv("val.csv")
    test = read_csv("test.csv")
    lexicon = sorted(set(train.loc[train.target != "NONE", "target"]), key=len, reverse=True)

    X, y, _ = train_candidates(train, lexicon, True)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2,5),
                                 min_df=2, max_features=350000, sublinear_tf=True)
    Xv = vectorizer.fit_transform(X)
    model = LogisticRegression(C=3, max_iter=300, class_weight="balanced")
    model.fit(Xv, y)

    Xval, _, mval = train_candidates(val, lexicon, False)
    pval = model.predict_proba(vectorizer.transform(Xval))[:,1]
    by_id = {}
    for meta, prob in zip(mval, pval):
        cid, vertical, span, gold = meta
        by_id.setdefault(cid, []).append((span, float(prob), vertical))
    tuned = {}
    for vertical in VERTICALS:
        subset = val[val.vertical == vertical]
        T = int((subset.target != "NONE").sum())
        best_f, best_t = -1.0, THRESHOLDS[vertical]
        grid = np.arange(0.20, 0.801, 0.025)
        if vertical == "Services":
            grid = np.arange(0.20, 0.701, 0.05)
        for threshold in grid:
            pp = {}
            for _, row in subset.iterrows():
                valid = [x for x in by_id.get(row.chat_id, []) if x[1] >= threshold]
                if valid:
                    valid.sort(key=lambda x: (amount(x[0], vertical) if amount(x[0], vertical) is not None else -1, x[1]))
                    pp[row.chat_id] = valid[-1][0]
                else:
                    pp[row.chat_id] = "NONE"
            P = sum(pp[row.chat_id] != "NONE" for _, row in subset.iterrows())
            C = sum(pp[row.chat_id] == row.target and row.target != "NONE" for _, row in subset.iterrows())
            f = 2 * C / (P + T) if P + T else 0.0
            if f > best_f:
                best_f, best_t = f, float(threshold)
        tuned[vertical] = best_t
    THRESHOLDS.update(tuned)
    print("Tuned thresholds:", THRESHOLDS)

    predictions = {}
    for _, row in val.iterrows():
        valid = [x for x in by_id.get(row.chat_id, [])
                 if x[1] >= THRESHOLDS[row.vertical]]
        if valid:
            valid.sort(key=lambda x: (amount(x[0], row.vertical) if amount(x[0], row.vertical) is not None else -1, x[1]))
            predictions[row.chat_id] = valid[-1][0]
        else:
            predictions[row.chat_id] = "NONE"
    scores = {}
    for vertical in VERTICALS:
        subset = val[val.vertical == vertical]
        T = int((subset.target != "NONE").sum())
        P = sum(predictions[r.chat_id] != "NONE" for _, r in subset.iterrows())
        C = sum(predictions[r.chat_id] == r.target and r.target != "NONE"
                for _, r in subset.iterrows())
        scores[vertical] = 2*C/(P+T) if P+T else 0
    print("Validation macro-F1:", round(sum(scores.values())/4, 5))
    print("Per vertical:", {k: round(v, 5) for k,v in scores.items()})

    Xt, _, mt = train_candidates(test, lexicon, False)
    pt = model.predict_proba(vectorizer.transform(Xt))[:,1]
    by_id = {}
    for meta, prob in zip(mt, pt):
        cid, vertical, span, _ = meta
        by_id.setdefault(cid, []).append((span, float(prob), vertical))
    with open("answer.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        for _, row in test.iterrows():
            valid = [x for x in by_id.get(row.chat_id, [])
                     if x[1] >= THRESHOLDS[row.vertical]]
            if valid:
                valid.sort(key=lambda x: (amount(x[0], x[2]) if amount(x[0], x[2]) is not None else -1, x[1]))
                answer = valid[-1][0]
            else:
                answer = "NONE"
            writer.writerow([str(row.chat_id), answer])
    print("Saved answer.csv")

if __name__ == "__main__":
    main()
