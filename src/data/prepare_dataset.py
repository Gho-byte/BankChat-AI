import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset, Dataset
from src.utils import load_config


def validate_example(example):
    instruction = example.get("instruction")
    response = example.get("response")

    return (
        isinstance(instruction, str)
        and instruction.strip() != ""
        and isinstance(response, str)
        and response.strip() != ""
    )


def clean_dataset(dataset):
    df = dataset.to_pandas()

    initial_rows = len(df)

    df = df.dropna(subset=["instruction", "response"])

    df["instruction"] = df["instruction"].str.strip()
    df["response"] = df["response"].str.strip()

    df = df[(df["instruction"] != "") & (df["response"] != "")]

    df = df.drop_duplicates()

    removed_rows = initial_rows - len(df)

    print(f"Initial rows: {initial_rows}")
    print(f"Removed rows: {removed_rows}")
    print(f"Remaining rows: {len(df)}")

    return Dataset.from_pandas(df, preserve_index=False)


def format_example(example, system_prompt):
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["response"]},
        ],
        "category": example["category"],
        "intent": example["intent"],
    }


def save_jsonl(dataset, file_path):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:
        for example in dataset:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")


def prepare_dataset():
    config = load_config("configs/dataset_config.yaml")

    dataset = load_dataset(config["dataset_name"], split="train")

    if config["max_samples"] is not None:
        dataset = dataset.select(range(min(config["max_samples"], len(dataset))))

    dataset = clean_dataset(dataset)

    dataset = dataset.map(
        lambda example: format_example(example, config["system_prompt"])
    )

    split = dataset.train_test_split(
        test_size=config["validation_size"] + config["test_size"], seed=config["seed"]
    )

    train_dataset = split["train"]

    validation_test = split["test"].train_test_split(
        test_size=(
            config["test_size"] / (config["validation_size"] + config["test_size"])
        ),
        seed=config["seed"],
    )

    validation_dataset = validation_test["train"]
    test_dataset = validation_test["test"]

    save_jsonl(train_dataset, f"{config['processed_data_path']}/train.jsonl")

    save_jsonl(validation_dataset, f"{config['processed_data_path']}/val.jsonl")

    save_jsonl(test_dataset, f"{config['test_data_path']}/test.jsonl")

    print("Dataset preparation completed successfully!")
    print(f"Train: {len(train_dataset)}")
    print(f"Validation: {len(validation_dataset)}")
    print(f"Test: {len(test_dataset)}")


if __name__ == "__main__":
    prepare_dataset()
