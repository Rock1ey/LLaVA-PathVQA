import argparse
import json
import os
import re
import string
from collections import Counter


def normalize_text(text):
    text = str(text).lower()
    text = "".join(ch if ch not in string.punctuation else " " for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(pred, gt):
    pred_tokens = normalize_text(pred).split()
    gt_tokens = normalize_text(gt).split()
    if len(pred_tokens) == 0 and len(gt_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def normalized_em(pred, gt):
    return float(normalize_text(pred) == normalize_text(gt))


def normalize_yes_no(text):
    normalized = str(text).strip().lower()
    normalized = normalized.strip(string.whitespace + string.punctuation)
    normalized = "".join(ch if ch not in string.punctuation else " " for ch in normalized)
    tokens = normalized.split()
    if tokens and tokens[0] in {"yes", "no"}:
        return tokens[0]
    return None


def load_answers(path):
    answers = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            answers[int(row["question_id"])] = row["text"]
    return answers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers-file", required=True)
    parser.add_argument("--ref-file", required=True)
    parser.add_argument("--output-file", default=None)
    args = parser.parse_args()

    answers = load_answers(args.answers_file)
    refs = json.load(open(args.ref_file, "r", encoding="utf-8"))

    yes_no_total = 0
    yes_no_correct = 0
    true_positive = 0
    false_positive = 0
    false_negative = 0
    other_total = 0
    other_f1_sum = 0.0
    other_em_sum = 0.0

    for ref in refs:
        question_id = int(ref["question_id"])
        pred = answers.get(question_id, "")
        gt = ref["gt_ans"]
        answer_type = ref["answer_type"]

        if answer_type == "yes/no":
            yes_no_total += 1
            pred_yn = normalize_yes_no(pred)
            gt_yn = normalize_yes_no(gt)
            if pred_yn is not None and pred_yn == gt_yn:
                yes_no_correct += 1
            if pred_yn == "yes" and gt_yn == "yes":
                true_positive += 1
            elif pred_yn == "yes" and gt_yn != "yes":
                false_positive += 1
            elif pred_yn != "yes" and gt_yn == "yes":
                false_negative += 1
        elif answer_type == "other":
            other_total += 1
            other_f1_sum += token_f1(pred, gt)
            other_em_sum += normalized_em(pred, gt)

    yes_no_acc = yes_no_correct / yes_no_total * 100 if yes_no_total else 0.0
    denom = 2 * true_positive + false_positive + false_negative
    yes_no_f1 = 2 * true_positive / denom * 100 if denom else 0.0
    other_token_f1 = other_f1_sum / other_total * 100 if other_total else 0.0
    other_norm_em = other_em_sum / other_total * 100 if other_total else 0.0

    metrics = {
        "agg_metrics": (yes_no_f1 + other_token_f1) / 2,
        "yes_no_acc": yes_no_acc,
        "yes_no_f1": yes_no_f1,
        "other_token_f1": other_token_f1,
        "other_norm_em": other_norm_em,
        "yes_no_count": yes_no_total,
        "other_count": other_total,
        "total_count": yes_no_total + other_total,
    }

    print(json.dumps(metrics, ensure_ascii=False))
    if args.output_file:
        os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
