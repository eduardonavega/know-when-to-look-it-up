# Know When to Look It Up

**When should a language model answer, consult a knowledge graph, or abstain?**

Final project for the Knowledge and Language course (MSc in Informatics Engineering, University of Coimbra, 2026/2027), by **Eduardo Navega** and **Francisco Martins**.

A factual question answering system built on PopQA, Wikidata and a deliberately small open model (Qwen2.5-1.5B-Instruct, CPU). It estimates how confident the model is, calibrates that estimate, and uses an expected-utility policy in two stages: decide before querying, then update the confidence after retrieval.

## Results

Evaluated on 1,000 questions, stratified by entity popularity.

| System | Accuracy |
|---|---:|
| Model alone, no lookup | 13.5% |
| Always query Wikidata, entity already known (oracle linking) | 94.9% |
| Always query Wikidata, entity found from the question text | 61.3% |

| Policy | Utility per question |
|---|---:|
| Raw, uncalibrated confidence | -0.06 |
| Always query | +0.13 |
| Popularity and relation baseline | +0.24 |
| **Calibrated two-stage policy** | **+0.25** |

Utility: +1 for a correct answer, -1 for a wrong one, 0 for abstaining, -0.1 per query.

- Most of the gain comes from abstaining after a doubtful lookup.
- Entity linking causes 85% of the remaining errors when always querying.
- The cheap baseline is nearly as good: the difference to the calibrated policy is not statistically significant.

![Utility against query cost](report/fig/utility_vs_query_cost.png)

## Methods

- **Uncertainty signals:** sequence probability, self-consistency, answer entropy, semantic entropy (NLI clustering) and verbalised confidence
- **Calibration:** Platt scaling, isotonic regression, logistic regression and temperature scaling
- **Linking:** entity and relation extraction by the LLM, Wikidata search, SPARQL
- **Evaluation:** AUROC, ECE, Brier score, risk-coverage curves and paired bootstrap confidence intervals

## Run

```bash
cd code
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_cp1.py --n 1000 --k 5 --exclude-dev
python run_linking_dev.py
python run_cp2.py
python run_signals.py --dtype bfloat16
python run_analysis.py
```

Download [PopQA](https://huggingface.co/datasets/akariasai/PopQA) first and save it as `code/data/popqa.tsv`. Cached lookups and all results are included.

Full report (Portuguese): [`report/report.pdf`](report/report.pdf). Detailed notes on the code (Portuguese): [`code/README.md`](code/README.md).

Generative AI was used to support coding, analysis scripts and writing, as declared in the report.
