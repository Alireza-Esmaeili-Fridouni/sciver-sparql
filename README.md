# Claim Evidence Verification

This repository contains code, data organization, and model outputs for automated evidence-based verification of scientific claims.

The project studies how scientific claims can be represented semantically and checked automatically against the evidence provided in scientific papers. The central idea is to model evidence as an ontology-based evidence graph and to use language models to translate natural-language scientific claims into executable SPARQL `ASK` queries. The generated queries are then evaluated against the evidence graph to determine whether each claim is supported by the evidence. The repository also includes a direct LLM classification baseline and perturbed evidence graphs for investigating the sensitivity of claim verification to changes in the evidence.

## Method Overview

The workflow combines manual knowledge engineering with LLM-based semantic query generation:

1. Scientific evidence from papers is represented as an evidence graph.
2. A natural-language claim and its corresponding ontology are provided to an LLM.
3. The LLM generates a SPARQL `ASK` query intended to verify the claim.
4. The generated query is executed against the ontology using `rdflib`.
5. The execution result is compared with the original claim label.
6. The generated query is also compared with a manually written ground-truth SPARQL query.

In this setup, the evidence graph represents the evidence, while the SPARQL `ASK` query represents the claim in a computationally testable form.

The repository supports three complementary research directions:

| Approach | Input | Output | Purpose |
| --- | --- | --- | --- |
| SPARQL-based verification | Claim and original evidence graph | Executable SPARQL `ASK` query and Boolean result | Evaluate semantic query generation and claim verification |
| Perturbed-evidence experiments | Same claim and a modified version of its evidence graph | Query execution result on altered evidence | Examine whether verification responds to changes in the evidence |
| Direct classification baseline | Claim and evidence graph | Boolean prediction from the LLM | Compare direct classification with explicit query-based verification |

The perturbed evidence graphs enable paired experiments with original and modified evidence; the existing query-evaluation notebook uses the original graphs.

## Dataset

The project uses samples from the **SciVer** benchmark. SciVer was selected because its samples are expert-annotated, making it suitable for a high-quality evaluation of claim verification over scientific evidence.

From the original SciVer data, 127 samples were selected to create **SciVerSPARQL**, a curated subset for SPARQL-based scientific claim verification. Each sample corresponds to an image of a scientific table and includes a manually constructed ontology / evidence graph created with Protege, together with a manually written reference SPARQL `ASK` query tested in GraphDB.
The source benchmark can be accessed via the [SciVer dataset on Hugging Face](https://huggingface.co/datasets/chengyewang/SciVer) and the [SciVer GitHub repository](https://github.com/QDRhhhh/SciVer).

## Sample Structure

All selected samples are stored under the `data/` directory. Each sample has its own folder, for example:

```text
data/
  10-2409.00700v1/
    2409.00700v1.json
    2409.00700v1-Table1-1.png
    claim.json
    2409.00700v1-Table1.json
    2409_00700v1.ttl
    2409_00700v1_perturbed.ttl
    10-2409.00700v1.txt
```

Each sample folder contains:

- The full paper text or metadata, for example `2409.00700v1.json`.
- The table image used as evidence, for example `2409.00700v1-Table1-1.png`.
- The claim metadata extracted from `testset.json` or `valset.json`, saved as `claim.json`.
- The extracted table information in JSON / HTML-like format, for example `2409.00700v1-Table1.json`.
- The manually constructed ontology / evidence graph in Turtle format, for example `2409_00700v1.ttl`.
- A perturbed version of the evidence graph in Turtle format, for example `2409_00700v1_perturbed.ttl`.
- The manually written ground-truth SPARQL `ASK` query, for example `10-2409.00700v1.txt`.

## Perturbed Evidence Graphs

The dataset includes a perturbed version of the original evidence graph for each of the 127 samples. These graphs contain modified evidence assertions, such as numerical values, Boolean values, or relationships, while the original evidence graphs are retained.

The perturbed graphs make it possible to investigate whether the verification outcome changes in response to changes in the supplied evidence. For example, the same SPARQL `ASK` query can be executed against the original and perturbed graphs, and the resulting Boolean values can be compared. A change in the evidence does not necessarily imply a reversal of the original claim label.

Most perturbed graph files use the suffix `_perturbed.ttl`. The file `data/18-2409.09205v1/2409_09205v1_pereturbed.ttl` uses a different spelling of the suffix and should also be included when selecting perturbed graphs.

## LLM Query Generation

The LLM-based SPARQL query generation pipeline is implemented in `sparql_generation.py`.

For each sample, the ontology and the natural-language claim are given to a model. The model is prompted to generate a SPARQL `ASK` query that verifies whether the claim is supported by the ontology.

The following models are evaluated:

- `gpt-4.1-mini`
- `tiiuae/Falcon3-10B-Instruct`
- `Qwen/Qwen3-14B`
- `meta-llama/Llama-3.3-70B-Instruct`
- `microsoft/Phi-4-mini-instruct`
- `Qwen/Qwen3-Coder-30B-A3B-Instruct`

The implemented prompt settings include:

- `zeroshot`
- `twofewshot`
- `fewshot` (four examples)

The generated model outputs are stored in the `results/` directory as JSON files.

## Direct Classification Baseline

The direct classification baseline is implemented in `direct_classification.py`.

For each sample, the ontology and the natural-language claim are provided directly to an LLM using a zero-shot prompt. Instead of generating a SPARQL `ASK` query, the model is prompted to determine whether the claim is supported by the evidence graph and return a Boolean prediction (`true` or `false`).

Unlike SPARQL-based verification, this approach does not require the generation or execution of a semantic query. It provides a baseline for comparing the performance of direct LLM classification with the SPARQL-based approach using the same evidence representation.

The script stores the model responses, parsed Boolean predictions, original claim labels, and output-format information in JSON files in the `results-baseline/` directory. The repository also contains the saved GPT-4.1-mini direct classification output in `results/direct-gpt-4.1-mini.json`.

## Query Validation

Generated SPARQL queries are executed against the corresponding ontology using `rdflib`.

The outputs are separated into:

- `valid-queries/`: generated queries that were syntactically valid and executable by `rdflib`.
- `invalid-queries/`: generated queries that could not be executed because they were invalid or caused parsing/execution errors.

This separation makes it possible to measure not only whether a model predicts the correct claim label, but also whether it can generate executable semantic queries.

## Evaluation

The evaluation considers both claim-verification performance and query-generation quality. Direct classification can be evaluated by comparing the predicted Boolean values with the original claim labels. Perturbed evidence graphs enable additional experiments on evidence sensitivity.

### Claim Verification Metrics

`run-query-eval.ipynb` is used to execute generated SPARQL `ASK` queries against the corresponding ontologies with `rdflib` and compare the boolean query results with the original claim labels.

For executable queries, the query result is compared with the original claim label from the dataset. The following metrics are used:

- Confusion matrix
- Accuracy
- Macro-average precision
- Macro-average recall
- Macro-average F1-score
- Percentage of generated queries that execute without error

### Query Similarity Metrics

`evaluation.ipynb` is used to compare generated SPARQL queries with the manually written ground-truth queries and compute text-based query similarity scores.

The ground-truth SPARQL queries were manually written and tested in GraphDB before being used as references.

The following similarity metrics are used:

- ROUGE-L
- chrF
- BLEU

These metrics help evaluate how close each generated query is to the reference query, while execution-based metrics show whether the query actually works against the evidence graph.

Query execution and similarity metrics are specific to the SPARQL-based approach and do not apply to the direct classification baseline. The existing evaluation notebooks are intended for generated SPARQL queries; direct classification outputs should be excluded from their query-evaluation loops.

## Repository Layout

```text
.
├── data/                    # 127 samples with original and perturbed evidence graphs
├── example/                 # Example ontology and reference resources for few-shot prompting
├── invalid-queries/         # Generated SPARQL queries that failed execution
├── results/                 # Raw JSON outputs generated by each LLM
├── results-baseline/        # Direct classification outputs (generated by the script)
├── valid-queries/           # Executable generated SPARQL queries and results
├── sparql_generation.py     # LLM prompting and SPARQL generation pipeline
├── direct_classification.py # Direct Boolean claim classification baseline
├── run-query-eval.ipynb     # Executes generated queries and claim-label evaluation
└── evaluation.ipynb         # Computes query similarity metrics
```

## Reproducibility Notes

The project depends on manually created gold-standard resources:

- Ontologies were manually created with Protege.
- Ground-truth SPARQL `ASK` queries were manually written.
- Reference queries were tested in GraphDB.
- Generated queries were executed with `rdflib` for evaluation.
- Perturbed evidence graphs are provided alongside the original graphs to enable evidence-sensitivity experiments.

To run the SPARQL generation pipeline or direct classification baseline, configure the required OpenAI API key and Hugging Face token before executing `sparql_generation.py` or `direct_classification.py`. Local Hugging Face models may require substantial GPU memory depending on the selected model.

## Research Contribution

This repository provides a feasibility study for automated evidence-based scientific claim verification through semantic modeling. It shows how scientific-table evidence can be transformed into evidence graphs and how LLMs can be evaluated on their ability to generate executable SPARQL `ASK` queries for validating claims against those graphs. The direct classification baseline provides a comparison with query-based verification, while perturbed evidence graphs support the study of how changes in the supplied evidence affect verification outcomes.
