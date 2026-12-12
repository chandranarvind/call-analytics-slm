"""Prompts, reply parser and field-level scorer for the 8-field call-analytics task.

Used unchanged by notebooks/03_train_and_compare_models.ipynb for every model, so all reported
scores come from the same code. Standard library only.
"""
import json, re

INTENTS = ["billing_dispute", "cancel_service", "refund_request", "technical_issue", "plan_upgrade",
           "address_change", "payment_failed", "delivery_status", "account_locked", "general_inquiry"]
FIELDS = ["intent", "sentiment_start", "sentiment_end", "resolved",
          "greeting", "verification", "empathy", "compliance_disclosure"]
BOOLS = ["resolved", "greeting", "verification", "empathy", "compliance_disclosure"]

ASK = ("Analyse this customer-support call. Return JSON with keys: intent (one of: " + ", ".join(INTENTS) +
       "), sentiment_start and sentiment_end (positive|neutral|negative), resolved, greeting, verification, "
       "empathy, compliance_disclosure (true|false).")
PROMPT_A = ASK + " Return only the JSON.\n\nTranscript:\n{t}"
PROMPT_B = ASK + " First explain the less obvious labels in 2-3 sentences inside <reasoning></reasoning>, then give the JSON.\n\nTranscript:\n{t}"

def target_a(r):
    return json.dumps(r["labels"], ensure_ascii=False)

def target_b(r):
    return f"<reasoning>{r['rationale']}</reasoning>\n" + json.dumps(r["labels"], ensure_ascii=False)

def parse(reply):
    """Model reply -> dict of the 8 fields (None where missing/invalid), or None if no JSON."""
    if "</reasoning>" in reply:
        reply = reply.split("</reasoning>", 1)[1]
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    out = {}
    for f in FIELDS:
        v = d.get(f)
        if f in BOOLS:
            if isinstance(v, str): v = {"true": True, "false": False}.get(v.strip().lower())
            out[f] = v if isinstance(v, bool) else None
        else:
            v = str(v).strip().lower() if v is not None else None
            ok = INTENTS if f == "intent" else ["positive", "neutral", "negative"]
            out[f] = v if v in ok else None
    return out

def score_calls(replies, golds):
    """replies: raw model outputs; golds: list of gold dicts (8 fields)."""
    n = len(golds)
    parsed = [parse(r) for r in replies]
    res = {"json_valid": round(sum(p is not None for p in parsed) / n, 3)}
    for f in FIELDS:
        pairs = [(p.get(f) if p else None, g[f]) for p, g in zip(parsed, golds) if g.get(f) is not None]
        res[f] = round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None
    # macro-F1 for intent
    f1s = []
    present = {g["intent"] for g in golds} | {(p or {}).get("intent") for p in parsed}
    for c in [c for c in INTENTS if c in present]:
        tp = sum((p or {}).get("intent") == c and g["intent"] == c for p, g in zip(parsed, golds))
        fp = sum((p or {}).get("intent") == c and g["intent"] != c for p, g in zip(parsed, golds))
        fn = sum((p or {}).get("intent") != c and g["intent"] == c for p, g in zip(parsed, golds))
        prec = tp / (tp + fp) if tp + fp else 0; rec = tp / (tp + fn) if tp + fn else 0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0)
    res["intent_macro_f1"] = round(sum(f1s) / len(f1s), 3)
    res["avg_8_fields"] = round(sum(res[f] for f in FIELDS if res[f] is not None) / len(FIELDS), 3)
    return res
