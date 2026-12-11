from pathlib import Path

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

from src.utils import load_config
from src.model.loader import load_model_and_tokenizer
from src.model.lora_setup import setup_lora


def load_training_data(tokenizer):
    train_dataset = load_dataset(
        "json", data_files="data/processed/train.jsonl", split="train"
    )

    val_dataset = load_dataset(
        "json", data_files="data/processed/val.jsonl", split="train"
    )

    def format_conversation(example):
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )

        return {"text": text}

    train_dataset = train_dataset.map(
        format_conversation, remove_columns=train_dataset.column_names
    )

    val_dataset = val_dataset.map(
        format_conversation, remove_columns=val_dataset.column_names
    )

    return train_dataset, val_dataset


def train():
    config = load_config("configs/qlora_config.yaml")
    training_config = config["training"]

    model, tokenizer = load_model_and_tokenizer()

    model = setup_lora(model)

    train_dataset, val_dataset = load_training_data(tokenizer)

    training_args = SFTConfig(
        output_dir=training_config["output_dir"],
        num_train_epochs=training_config["num_train_epochs"],
        per_device_train_batch_size=training_config["per_device_train_batch_size"],
        per_device_eval_batch_size=training_config["per_device_eval_batch_size"],
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
        learning_rate=training_config["learning_rate"],
        logging_steps=training_config["logging_steps"],
        eval_strategy=training_config["eval_strategy"],
        eval_steps=training_config["eval_steps"],
        save_steps=training_config["save_steps"],
        fp16=training_config["fp16"],
        max_length=training_config["max_seq_length"],
        dataset_text_field="text",
        packing=False,
        report_to=training_config["report_to"],
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    trainer.train()

    adapter_dir = Path(training_config["output_dir"]).parent / "adapters"

    trainer.save_model(str(adapter_dir))

    tokenizer.save_pretrained(str(adapter_dir))

    print(f"Fine-tuning completed!")
    print(f"LoRA adapter saved to: {adapter_dir}")


if __name__ == "__main__":
    train()
