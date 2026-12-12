"""Score a constant majority-class predictor on the gold test set.

Predicts, for every call, the most frequent training-set value of each field and scores it with
the same scorer as the trained models. This is the reference point a trained model must clear
on each field. Usage: python src/majority_baseline.py [data_dir]
"""
import json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from call_scoring import FIELDS, score_calls

data = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent / "data")
train = [json.loads(l)["labels"] for l in open(data / "train.jsonl")]
gold = [json.loads(l)["gold"] for l in open(data / "test.jsonl")]

majority = {f: Counter(r[f] for r in train).most_common(1)[0][0] for f in FIELDS}
print("Majority prediction:", majority)
for k, v in score_calls([json.dumps(majority)] * len(gold), gold).items():
    print(f"{k:24s} {v}")
