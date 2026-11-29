"""校园报修工单分派。分类与评估仅使用 Python 标准库。"""
import argparse
import csv
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
LABELS = {"A": "水务", "B": "电气", "C": "网络", "D": "门窗家具及固定设施", "E": "人工复核"}
WORDS = {
    "A": "水龙头 花洒 地漏 下水 水管 冲水 水阀 漏水 停水 排水 喷头 水箱".split(),
    "B": "插座 跳闸 停电 开关 插头 灯管 照明 电源 吊扇 没电 顶灯 电闸".split(),
    "C": "校园网 网线 路由器 无线 wifi 认证 掉线 网口 网页 宽带 网络 联网".split(),
    "D": "窗户 门锁 抽屉 桌面 课桌 床板 窗框 门框 扶手 合页 椅脚 储物柜".split(),
    "E": "咨询 撤销 取消 预约 改约 改期 查一下 什么时候 报修时间 上门时间".split(),
}


def read_cases(name):
    with (BASE / "data" / (name + ".tsv")).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def features(text, bigrams):
    s = normalize(text)
    counts = Counter(s)
    if bigrams:
        counts.update(s[i:i + 2] for i in range(len(s) - 1))
    return counts


def keyword(text):
    s = normalize(text)
    hits = {c: sum(k in s for k in keys) for c, keys in WORDS.items()}
    best = max(hits.values())
    top = [c for c, n in hits.items() if n == best]
    return top[0] if best and len(top) == 1 else "E"


class NaiveBayes:
    def __init__(self, rows, bigrams=False):
        self.bigrams = bigrams
        self.vocabulary = set()
        self.counts = {c: Counter() for c in LABELS}
        documents = Counter()
        for row in rows:
            c = row["label"]
            f = features(row["text"], bigrams)
            self.counts[c].update(f)
            self.vocabulary.update(f)
            documents[c] += 1
        self.priors = {c: math.log(documents[c] / len(rows)) for c in LABELS}
        self.denoms = {c: sum(self.counts[c].values()) + len(self.vocabulary) for c in LABELS}

    def predict(self, text):
        known = {t: n for t, n in features(text, self.bigrams).items() if t in self.vocabulary}
        if not known:
            return "E", [], 0
        scores = dict(self.priors)
        for c in LABELS:
            for term, freq in known.items():
                prob = (self.counts[c][term] + 1) / self.denoms[c]
                scores[c] += freq * math.log(prob)
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        tied = math.isclose(ranked[0][1], ranked[1][1], rel_tol=0, abs_tol=1e-10)
        return "E" if tied else ranked[0][0], ranked, len(known)


def metrics(truth, pred):
    if len(truth) != len(pred) or not truth:
        raise ValueError("参考标签与预测数量须相同且非空")
    counts = {c: Counter() for c in LABELS}
    for gold, guess in zip(truth, pred):
        counts[gold][guess] += 1
    per_class = {}
    for c in LABELS:
        tp = counts[c][c]
        actual = sum(counts[c].values())
        called = sum(row[c] for row in counts.values())
        per_class[c] = {"correct": tp, "support": actual, "predicted": called,
                        "precision": tp / called if called else 0,
                        "recall": tp / actual if actual else 0,
                        "f1": 2 * tp / (actual + called) if actual + called else 0}
    correct = sum(counts[c][c] for c in LABELS)
    return {"n": len(truth), "correct": correct, "accuracy": correct / len(truth),
            "macro_f1": sum(v["f1"] for v in per_class.values()) / len(LABELS),
            "classes": per_class, "matrix": counts}


def evaluate(folder, llm):
    train, test = read_cases("train"), read_cases("test")
    ids = [r["id"] for r in train + test]
    texts = [normalize(r["text"]) for r in train + test]
    if len(set(ids)) != len(ids) or len(set(texts)) != len(texts):
        raise ValueError("存在重复编号或重复文本")
    uni, bi = NaiveBayes(train, False), NaiveBayes(train, True)
    training_check = {}
    for name, use_bigrams in (("unigram", False), ("uni_bigram", True)):
        guesses = [NaiveBayes(train[:i] + train[i + 1:], use_bigrams).predict(r["text"])[0]
                   for i, r in enumerate(train)]
        training_check[name] = metrics([r["label"] for r in train], guesses)
    predictions = {"keyword": [keyword(r["text"]) for r in test],
                   "unigram": [uni.predict(r["text"])[0] for r in test],
                   "uni_bigram": [bi.predict(r["text"])[0] for r in test]}
    if llm is not None:
        records = [json.loads(x) for x in llm.read_text(encoding="utf-8").splitlines()]
        for mode in ("short", "rules"):
            selected = [r for r in records if r["variant"] == mode]
            by_id = {}
            for r in selected:
                raw = r["raw"].strip()
                code = raw if raw in LABELS else "INVALID"
                if code != r["prediction"]:
                    raise ValueError(f"{r['id']} 的原始输出与已存标签不一致")
                by_id[r["id"]] = code
            if len(selected) != len(test) or set(by_id) != {r["id"] for r in test}:
                raise ValueError("大模型记录与测试集编号不符")
            predictions[mode] = [by_id[r["id"]] for r in test]
    gold = [r["label"] for r in test]
    rows = [{**r, **{name: pred[i] for name, pred in predictions.items()}} for i, r in enumerate(test)]
    report = {name: metrics(gold, guesses) for name, guesses in predictions.items()}
    for name, stats in report.items():
        stats["groups"] = {}
        for group in dict.fromkeys(r["group"] for r in test):
            subset = [r for r in rows if r["group"] == group]
            stats["groups"][group] = sum(r[name] == r["label"] for r in subset)
        print(f"{name:12} {stats['correct']:2}/{len(test)}   macro-F1={stats['macro_f1']:.4f}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "training_loo.json").write_text(json.dumps(training_check, ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (folder / "predictions.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def show(model, text):
    code, rank, n = model.predict(text)
    print(f"建议受理：{code}  {LABELS[code]}（命中 {n} 种已知特征）")
    if rank:
        print("前两类对数得分：" + "，".join(f"{LABELS[c]} {s:.2f}" for c, s in rank[:2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    predict = commands.add_parser("predict", help="判断一条工单")
    predict.add_argument("text")
    review = commands.add_parser("evaluate", help="重新计算测试集指标")
    review.add_argument("--out", type=Path, default=BASE / "results")
    review.add_argument("--llm-log", type=Path, help="读取另一次大模型推理产生的 JSONL 文件")
    args = parser.parse_args()
    if args.command == "evaluate":
        cached = BASE / "results" / "llm.jsonl"
        evaluate(args.out, args.llm_log or (cached if cached.exists() else None))
        return
    model = NaiveBayes(read_cases("train"), bigrams=False)
    if args.command == "predict":
        show(model, args.text)
        return
    print("输入报修描述，直接回车结束。")
    while True:
        try:
            text = input("工单> ").strip()
        except EOFError:
            return
        if not text:
            return
        show(model, text)


if __name__ == "__main__":
    main()
