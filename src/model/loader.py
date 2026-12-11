
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from src.utils import load_config


def load_model_and_tokenizer():
    config = load_config("configs/qlora_config.yaml")

    model_name = config["base_model_name"]

    model_config = config["model"]
    quant_config = config["quantization"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_config["load_in_4bit"],
        bnb_4bit_quant_type=quant_config["quant_type"],
        bnb_4bit_compute_dtype=getattr(
            torch,
            quant_config["compute_dtype"]
        ),
        bnb_4bit_use_double_quant=quant_config["use_double_quant"]
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=getattr(torch, model_config["torch_dtype"]),
        device_map=model_config["device_map"]
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer
