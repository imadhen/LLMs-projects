# LLM Engineering, Evaluation, and Fairness

A practical starter project for loading language models, generating text, measuring task quality and latency, and checking behavior across user groups. The included examples run with small sample data and heuristic checks; they do not claim to replace human review or validated safety evaluations.

## Setup

```bash
conda env create -f environment.yml
conda activate llm-project
cp .env.example .env
```

Alternatively, create a Python 3.10+ environment and install `requirements.txt`. Set `OPENAI_API_KEY` in `.env` to use the hosted client. The local Transformers adapter downloads model weights on first use; set `MODEL_NAME` or pass a model name explicitly to select a different model.

## Project layout

- `src/config.py` loads environment variables and YAML settings.
- `src/inference.py` provides optional Transformers and OpenAI generation clients, plus batch inference.
- `src/evaluation.py` includes exact-match accuracy, lexical groundedness, perturbation consistency, and latency measurements.
- `src/fairness.py` provides group-slice summaries and simple consistency, sentiment, and refusal indicators.
- `notebooks/` walks through loading, generation, evaluation, and fairness checks.
- `datasets/` contains small illustrative JSONL inputs. Do not treat these examples as representative or validated benchmark data.
- `evaluation/` and `experiments/` contain example configurations and sample reports.

## Quick start

From the repository root:

```python
from llm_project.src.config import load_environment, read_yaml
from llm_project.src.evaluation import task_accuracy

load_environment()
settings = read_yaml("llm_project/models/model_config.yaml")
score = task_accuracy(["Paris"], ["Paris"])
print(settings["model"]["name"], score)
```

To run local inference, install dependencies from `requirements.txt`, then:

```python
from llm_project.src.inference import TransformersGenerator

generator = TransformersGenerator.from_pretrained("google/flan-t5-small")
print(generator.generate("Give one benefit of renewable energy."))
```

All metrics in this starter are deliberately straightforward and inspectable. Lexical overlap is not a factuality guarantee, and the lightweight sentiment/toxicity/refusal indicators are demonstrations only. Validate metrics and datasets for the intended application before making deployment decisions.
