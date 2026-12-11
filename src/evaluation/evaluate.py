import json
from pathlib import Path

import torch
from peft import PeftModel
from src.utils import load_config
from src.model.loader import load_model_and_tokenizer


def load_test_data():
    with open("data/eval/test.jsonl", "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def generate_response(model, tokenizer, messages):
    prompt_messages = messages[:-1]

    inputs = tokenizer.apply_chat_template(
        prompt_messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )

    inputs = inputs.to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_tokens = outputs[0][inputs.shape[-1] :]

    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return response.strip()


def calculate_metrics(predictions, references):
    non_empty = sum(1 for prediction in predictions if prediction.strip())

    token_f1_scores = []

    for prediction, reference in zip(predictions, references):
        predicted_tokens = prediction.lower().split()
        reference_tokens = reference.lower().split()

        common_tokens = sum(
            min(predicted_tokens.count(token), reference_tokens.count(token))
            for token in set(predicted_tokens)
        )

        if not predicted_tokens or not reference_tokens:
            f1 = 0.0
        else:
            precision = common_tokens / len(predicted_tokens)
            recall = common_tokens / len(reference_tokens)

            if precision + recall == 0:
                f1 = 0.0
            else:
                f1 = 2 * precision * recall / (precision + recall)

        token_f1_scores.append(f1)

    mean_length = sum(len(prediction.split()) for prediction in predictions) / len(
        predictions
    )

    return {
        "non_empty_rate": non_empty / len(predictions),
        "token_f1": sum(token_f1_scores) / len(token_f1_scores),
        "mean_response_length": mean_length,
    }


def save_predictions(results, file_path):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


def evaluate():
    config = load_config("configs/qlora_config.yaml")

    test_data = load_test_data()

    references = [example["messages"][-1]["content"] for example in test_data]

    model, tokenizer = load_model_and_tokenizer()
    model.eval()

    baseline_predictions = []

    for example in test_data:
        response = generate_response(model, tokenizer, example["messages"])
        baseline_predictions.append(response)

    adapter_path = "outputs/adapters"

    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    finetuned_predictions = []

    for example in test_data:
        response = generate_response(model, tokenizer, example["messages"])
        finetuned_predictions.append(response)

    baseline_metrics = calculate_metrics(baseline_predictions, references)

    finetuned_metrics = calculate_metrics(finetuned_predictions, references)

    baseline_results = []
    finetuned_results = []

    for i, example in enumerate(test_data):
        baseline_results.append(
            {
                "category": example["category"],
                "intent": example["intent"],
                "reference": references[i],
                "prediction": baseline_predictions[i],
            }
        )

        finetuned_results.append(
            {
                "category": example["category"],
                "intent": example["intent"],
                "reference": references[i],
                "prediction": finetuned_predictions[i],
            }
        )

    save_predictions(baseline_results, "data/eval/baseline_predictions.jsonl")

    save_predictions(finetuned_results, "data/eval/finetuned_predictions.jsonl")

    metrics = {"baseline": baseline_metrics, "finetuned": finetuned_metrics}

    with open("data/eval/metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("Evaluation completed!")
    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    evaluate()
