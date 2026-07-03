# Claim Evidence Verification

This repository contains code, data organization, and model outputs for automated evidence-based verification of scientific claims.

The project studies how scientific claims can be represented semantically and checked automatically against the evidence provided in scientific papers. The central idea is to model evidence as an ontology-based evidence graph and to use language models to translate natural-language scientific claims into executable SPARQL `ASK` queries. The generated queries are then evaluated against the evidence graph to determine whether each claim is supported by the evidence.

## Method Overview

The workflow combines manual knowledge engineering with LLM-based semantic query generation:

1. Scientific evidence from papers is represented as an evidence graph.
2. A natural-language claim and its corresponding ontology are provided to an LLM.
3. The LLM generates a SPARQL `ASK` query intended to verify the claim.
4. The generated query is executed against the ontology using `rdflib`.
5. The execution result is compared with the original claim label.
6. The generated query is also compared with a manually written ground-truth SPARQL query.

In this setup, the evidence graph represents the evidence, while the SPARQL `ASK` query represents the claim in a computationally testable form.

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
    10-2409.00700v1.txt
```

Each sample folder contains:

- The full paper text or metadata, for example `2409.00700v1.json`.
- The table image used as evidence, for example `2409.00700v1-Table1-1.png`.
- The claim metadata extracted from `testset.json` or `valset.json`, saved as `claim.json`.
- The extracted table information in JSON / HTML-like format, for example `2409.00700v1-Table1.json`.
- The manually constructed ontology / evidence graph in Turtle format, for example `2409_00700v1.ttl`.
- The manually written ground-truth SPARQL `ASK` query, for example `10-2409.00700v1.txt`.

## LLM Query Generation

The main LLM pipeline is implemented in `llm.py`.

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
- `fourfewshot`

The generated model outputs are stored in the `results/` directory as JSON files.

## Query Validation

Generated SPARQL queries are executed against the corresponding ontology using `rdflib`.

The outputs are separated into:

- `valid-queries/`: generated queries that were syntactically valid and executable by `rdflib`.
- `invalid-queries/`: generated queries that could not be executed because they were invalid or caused parsing/execution errors.

This separation makes it possible to measure not only whether a model predicts the correct claim label, but also whether it can generate executable semantic queries.

## Evaluation

The evaluation considers both claim-verification performance and query-generation quality.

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

## Repository Layout

```text
.
├── data/              # 127 manually prepared SciVer-based samples
├── invalid-queries/   # Generated SPARQL queries that failed execution
├── results/           # Raw JSON outputs generated by each LLM
├── valid-queries/     # Executable generated SPARQL queries and results
├── llm.py             # LLM prompting and SPARQL generation pipeline
├── run-query-eval.ipynb # Executes generated queries and claim-label evaluation
└── evaluation.ipynb   # Computes query similarity metrics
```

## Reproducibility Notes

The project depends on manually created gold-standard resources:

- Ontologies were manually created with Protege.
- Ground-truth SPARQL `ASK` queries were manually written.
- Reference queries were tested in GraphDB.
- Generated queries were executed with `rdflib` for evaluation.

To run the LLM generation pipeline, configure the required OpenAI API key and Hugging Face token before executing the scripts. Local Hugging Face models may require substantial GPU memory depending on the selected model.

## Research Contribution

This repository provides a feasibility study for automated evidence-based scientific claim verification through semantic modeling. It shows how scientific-table evidence can be transformed into evidence graphs and how LLMs can be evaluated on their ability to generate executable SPARQL `ASK` queries for validating claims against those graphs.
