# BankChat AI

Chatbot de support bancaire spécialisé, construit par **fine-tuning QLoRA** d'un petit modèle de langage open weights. Le projet couvre tout le cycle de vie : préparation des données, entraînement, évaluation, fusion des poids, déploiement sur GPU avec vLLM, tests d'API et interface de démonstration Gradio.

> **Avertissement — projet pédagogique uniquement.** Ce chatbot peut se tromper, omettre des informations ou inventer des réponses. Il ne doit pas être utilisé pour des décisions bancaires réelles, ni en production, ni comme source d'information financière fiable.

## Cas d'usage

Le modèle est entraîné pour répondre à des demandes courantes de support bancaire :

- activation ou blocage d'une carte ;
- consultation de solde ;
- virement ;
- contestation de paiement.

Les demandes hors de ce périmètre doivent être refusées poliment ou redirigées vers un conseiller.

## Stack technique

| Composant | Choix |
|---|---|
| Modèle de base | `Qwen/Qwen2.5-3B-Instruct` ou `meta-llama/Llama-3.2-3B-Instruct` |
| Fine-tuning | QLoRA (quantification 4 bits NF4, PEFT, TRL `SFTTrainer`) |
| Dataset | [`bitext/Bitext-retail-banking-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset) |
| Inférence | Transformers + PEFT, puis vLLM (API compatible OpenAI) |
| Déploiement | GPU loué sur Vast.ai |
| Tests API | Postman via tunnel SSH |
| Interface | Gradio |
| Gestion de l'environnement | Python + `uv` |

## Structure du projet

```text
BankChat-AI/
├── configs/                  # Configurations YAML (modèle, LoRA, entraînement)
├── data/
│   ├── raw/                  # Données brutes (ignorées par git)
│   ├── processed/            # train.jsonl et val.jsonl au format messages
│   └── eval/                 # test.jsonl figé pour l'évaluation
├── notebooks/
│   └── qlora_vast.ipynb      # Notebook d'expérimentation QLoRA sur Vast.ai
├── src/
│   ├── utils.py              # Chargement des configurations YAML
│   ├── data/
│   │   └── prepare_dataset.py # Téléchargement HF, filtrage, formatage messages et splits
│   ├── model/
│   │   ├── loader.py         # Chargement 4-bit (BitsAndBytes) + tokenizer
│   │   └── lora_setup.py     # Configuration LoraConfig et préparation k-bit (PEFT)
│   ├── training/
│   │   └── train.py          # Entraînement QLoRA avec SFTTrainer
│   ├── evaluation/
│   │   └── evaluate.py       # Évaluation comparative base vs fine-tuné
│   └── inference/
│       ├── predict.py        # Inférence avec le modèle de base ou l'adaptateur LoRA
│       └── merge_and_export.py # Fusion des poids LoRA dans le modèle de base
├── outputs/
│   ├── checkpoints/          # Checkpoints intermédiaires
│   ├── adapters/             # Adaptateur QLoRA final sauvegardé
│   └── logs/                 # Logs d'entraînement
├── pyproject.toml
└── README.md
```

## Prérequis

- Python 3.11 ou supérieur ;
- [`uv`](https://docs.astral.sh/uv/) ;
- un GPU compatible CUDA (VRAM suffisante pour un modèle 3B en 4 bits) ;
- un compte Hugging Face et un token si le modèle nécessite un accès autorisé ;
- un compte Vast.ai pour le déploiement ;
- Postman pour les tests d'API.

## Installation

```bash
git clone https://github.com/Gho-byte/BankChat-AI.git
cd BankChat-AI
uv sync
```

Créer un fichier `.env` à la racine (non versionné) avec les secrets nécessaires :

```bash
HF_TOKEN=hf_...
```

Les paramètres non sensibles (nom du modèle, chemins, hyperparamètres LoRA et SFT) sont centralisés dans `configs/`.

## Pipeline

### 1. Préparation des données

Télécharge le dataset Bitext, filtre et nettoie les exemples, puis génère les splits au format `messages` :

```bash
uv run python -m src.data.prepare_dataset
```

Sorties :

- `data/processed/train.jsonl`
- `data/processed/val.jsonl`
- `data/eval/test.jsonl` (jeu de test figé, réutilisé pour toutes les évaluations)

### 2. Entraînement QLoRA

```bash
uv run python -m src.training.train
```

L'entraînement utilise :

- une quantification 4 bits NF4 ;
- un adaptateur LoRA configuré dans `src/model/lora_setup.py` ;
- `SFTTrainer` avec suivi des pertes d'entraînement et de validation ;
- des checkpoints dans `outputs/checkpoints/` et l'adaptateur final dans `outputs/adapters/`.

### 3. Évaluation comparative

```bash
uv run python -m src.evaluation.evaluate
```

Le script compare le modèle de base et le modèle fine-tuné sur le même jeu de test et produit un tableau de métriques (réponses non vides, Token F1, longueur moyenne) ainsi qu'une analyse qualitative des erreurs et hallucinations.

### 4. Inférence locale

```bash
uv run python -m src.inference.predict --prompt "Comment bloquer ma carte ?"
```

La fonction de prédiction charge indifféremment le modèle de base ou l'adaptateur LoRA, applique le même system prompt qu'à l'entraînement et gère les entrées vides ou hors sujet.

### 5. Fusion et export

```bash
uv run python -m src.inference.merge_and_export
```

L'adaptateur est fusionné dans le modèle de base (rechargé en BF16, sans quantification) puis exporté dans `outputs/merged_model/`, prêt pour vLLM.

### 6. Déploiement vLLM

Sur l'instance Vast.ai :

```bash
vllm serve outputs/merged_model \
  --host 0.0.0.0 \
  --port 8001 \
  --max-model-len 4096
```

L'API expose les endpoints compatibles OpenAI `/v1/models` et `/v1/chat/completions`.

### 7. Tests Postman

Un tunnel SSH relie le port local au serveur vLLM :

```bash
ssh -L 8001:localhost:8001 <user>@<host> -p <port>
```

La collection Postman couvre les cas bancaires, les demandes hors sujet et les entrées invalides. Les captures et la collection exportée servent de preuves de test.

### 8. Interface Gradio

L'interface conversationnelle appelle l'API vLLM avec le même system prompt et affiche un avertissement pédagogique à l'utilisateur.

## Évaluation et résultats

Les résultats détaillés (métriques, exemples de réponses, erreurs observées, limites) seront consignés ici et dans le rapport du projet au fur et à mesure de l'avancement.

## Limites connues

- Réponses parfois incomplètes ou hors sujet, en particulier pour les demandes ambiguës.
- Risque d'hallucination sur les procédures, frais ou conditions bancaires.
- Le modèle ne remplace ni un conseiller, ni la documentation officielle d'une banque.
- Le dataset Bitext est synthétique et ne couvre pas toutes les situations réelles.

## Suivi du projet

La planification est suivie dans Jira sur le board **BankChat AI (BA)** : 12 Epics (cadrage, environnement, données, tokenizer, baseline, QLoRA, évaluation, fusion, déploiement, tests, documentation, interface) et les Stories associées.
