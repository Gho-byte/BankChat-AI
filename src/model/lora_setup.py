from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from src.utils import load_config


def setup_lora(model):
    config = load_config("configs/qlora_config.yaml")
    lora_config = config["lora"]

    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=lora_config["r"],
        lora_alpha=lora_config["lora_alpha"],
        lora_dropout=lora_config["lora_dropout"],
        bias=lora_config["bias"],
        task_type=lora_config["task_type"],
        target_modules=lora_config["target_modules"],
    )

    model = get_peft_model(model, peft_config)

    model.print_trainable_parameters()

    return model
