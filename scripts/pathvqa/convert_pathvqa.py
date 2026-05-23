import argparse
import json
import os
import pickle
import string


SHORT_ANSWER_PROMPT = "Question: {question} Short answer:"

TYPED_YES_NO_PROMPT = """Answer the medical question according to the pathology image.
Please answer only "yes" or "no".

Question: {question}
Answer:"""

TYPED_OTHER_PROMPT = """Answer the medical visual question according to the pathology image.
Provide a short and concise medical answer.

Question: {question}
Answer:"""


def answers_from_label(label):
    if isinstance(label, dict) and label:
        return [
            answer
            for answer, _ in sorted(label.items(), key=lambda item: item[1], reverse=True)
        ]
    if isinstance(label, str):
        return [label]
    return [""]


def normalize_yes_no_answer(answer):
    answer = str(answer).strip().lower()
    answer = answer.strip(string.whitespace + string.punctuation)
    tokens = answer.split()
    if tokens and tokens[0] in {"yes", "no"}:
        return tokens[0]
    return answer


def format_prompt(question, answer_type, prompt_style):
    question = question.strip()
    if prompt_style == "short_answer":
        return SHORT_ANSWER_PROMPT.format(question=question)
    if prompt_style == "raw":
        return question
    if prompt_style == "typed":
        if answer_type == "yes/no":
            return TYPED_YES_NO_PROMPT.format(question=question)
        return TYPED_OTHER_PROMPT.format(question=question)
    raise ValueError(f"Unsupported prompt_style: {prompt_style}")


def image_relpath(img_id):
    split = img_id.split("_", 1)[0]
    return os.path.join(split, f"{img_id}.jpg").replace("\\", "/")


def load_rows(pvqa_root, split):
    ann_path = os.path.join(pvqa_root, "qas", f"{split}_vqa.pkl")
    with open(ann_path, "rb") as f:
        rows = pickle.load(f)
    return [row for row in rows if row.get("answer_type") != "number"]


def convert_train(rows, prompt_style):
    converted = []
    for row in rows:
        answer_type = row.get("answer_type", "other")
        answers = answers_from_label(row.get("label", {}))
        if answer_type == "yes/no":
            answers = [normalize_yes_no_answer(answer) for answer in answers]

        converted.append(
            {
                "id": str(row["question_id"]),
                "image": image_relpath(row["img_id"]),
                "answer_type": answer_type,
                "conversations": [
                    {
                        "from": "human",
                        "value": "<image>\n"
                        + format_prompt(row["sent"], answer_type, prompt_style),
                    },
                    {"from": "gpt", "value": answers[0]},
                ],
            }
        )
    return converted


def convert_eval(rows, prompt_style):
    questions = []
    refs = []
    for row in rows:
        answer_type = row.get("answer_type", "other")
        answers = answers_from_label(row.get("label", {}))
        if answer_type == "yes/no":
            answers = [normalize_yes_no_answer(answer) for answer in answers]

        question_id = int(row["question_id"])
        questions.append(
            {
                "question_id": question_id,
                "image": image_relpath(row["img_id"]),
                "text": format_prompt(row["sent"], answer_type, prompt_style),
            }
        )
        refs.append(
            {
                "question_id": question_id,
                "gt_ans": answers[0],
                "answer_type": answer_type,
            }
        )
    return questions, refs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pvqa-root", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--format", choices=["train", "eval"], required=True)
    parser.add_argument(
        "--prompt-style",
        choices=["short_answer", "typed", "raw"],
        default="short_answer",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--ref-output", default=None)
    args = parser.parse_args()

    rows = load_rows(args.pvqa_root, args.split)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    if args.format == "train":
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(convert_train(rows, args.prompt_style), f, ensure_ascii=False, indent=2)
    else:
        questions, refs = convert_eval(rows, args.prompt_style)
        with open(args.output, "w", encoding="utf-8") as f:
            for question in questions:
                f.write(json.dumps(question, ensure_ascii=False) + "\n")

        if args.ref_output is None:
            raise ValueError("--ref-output is required for eval format.")
        os.makedirs(os.path.dirname(args.ref_output), exist_ok=True)
        with open(args.ref_output, "w", encoding="utf-8") as f:
            json.dump(refs, f, ensure_ascii=False, indent=2)

    print(f"Converted {len(rows)} {args.split} records to {args.output}")


if __name__ == "__main__":
    main()
