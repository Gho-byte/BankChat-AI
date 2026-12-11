import torch
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from src.utils import load_config


def merge_and_export():
    config = load_config("configs/qlora_config.yaml")

    model_name = config["base_model_name"]
    adapter_path = "outputs/adapters"
    export_path = Path("outputs/merged_model")

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )

    model = PeftModel.from_pretrained(model, adapter_path)

    model = model.merge_and_unload()

    export_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(export_path, safe_serialization=True)

    tokenizer.save_pretrained(export_path)

    print("Model merged and exported successfully!")
    print(f"Export path: {export_path}")


if __name__ == "__main__":
    merge_and_export()
