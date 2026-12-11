import torch
from peft import PeftModel

from src.utils import load_config
from src.model.loader import load_model_and_tokenizer


def predict(prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    dataset_config = load_config("configs/dataset_config.yaml")
    qlora_config = load_config("configs/qlora_config.yaml")

    model, tokenizer = load_model_and_tokenizer()

    model = PeftModel.from_pretrained(model, "outputs/adapters")

    model.eval()

    messages = [
        {"role": "system", "content": dataset_config["system_prompt"]},
        {"role": "user", "content": prompt.strip()},
    ]

    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )

    max_length = qlora_config["training"]["max_seq_length"]

    if inputs.shape[-1] > max_length:
        raise ValueError(
            f"Prompt is too long. Maximum input length: {max_length} tokens."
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


if __name__ == "__main__":
    user_prompt = input("Enter your banking question: ")

    try:
        answer = predict(user_prompt)
        print("\nBankChat AI:", answer)

    except ValueError as error:
        print("Error:", error)
