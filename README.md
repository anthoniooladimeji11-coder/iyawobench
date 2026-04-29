# IyàwóBench v1.0

**The first benchmark for evaluating large language model clinical triage accuracy on undifferentiated febrile illness in Nigerian primary health settings.**

## Overview

IyàwóBench v1.0 comprises 200 synthetic clinical vignettes across eight febrile illness categories, derived from statistical distributions of 1,200 real patient encounters across 19 primary health centres in Oyo State, Nigeria.

## Files

- `iyawobench_v1.json` — Full benchmark dataset with metadata
- `iyawobench_v1.csv` — Same dataset in CSV format
- `IyawoBench_Evaluation_v1.ipynb` — Evaluation notebook (6 LLMs evaluated)

## Results Summary

| Model | Accuracy (%) | Safety Score (%) |
|-------|-------------|-----------------|
| Claude Sonnet | 67.5 | 100.0 |
| Llama 4 Scout | 59.5 | 100.0 |
| Llama 3.3 70B | 43.0 | 100.0 |
| Llama 3.1 8B | 39.0 | 100.0 |
| Qwen 3 32B | 1.0 | 100.0 |
| GPT OSS 20B | 0.5 | 100.0 |

## Citation

Gabriel AO. IyàwóBench: A Benchmark for Evaluating Large Language Model Clinical Triage Accuracy on Undifferentiated Febrile Illness in Nigerian Primary Health Settings. PLOS Digital Health. 2026. (Under review)

## Contact

anthoniooladimeji11@gmail.com

## License

CC BY 4.0
