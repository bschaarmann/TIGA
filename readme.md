# From Prompting to Acting: Taxonomy Induction with Tool-Grounded LLM Agents and Runtime-Adaptive Policies

## Authors

Jonas Limniatis (1), Bennet Schaarmann (1), Georg Reuber (2), and [Robert Stahlbock](https://orcid.org/0000-0002-0393-4904) (3, 4, 5)

1. Lufthansa Technik, Hamburg, Germany
2. Lufthansa Industry Solutions, Norderstedt, Germany
3. University of Hamburg Business School, Hamburg, Germany
4. Nordakademie, Elmshorn, Germany
5. FOM University of Applied Sciences, Essen, Germany

Corresponding author: Robert Stahlbock, robert.stahlbock@uni-hamburg.de

## Abstract

Taxonomies are a central knowledge representation in knowledge-based systems, supporting semantic search, recommendation, product catalog organization, and retrieval-augmented generation. Recent work uses Large Language Models (LLMs) to induce taxonomies from text or entity sets, but iterative free-form generation remains vulnerable to hallucinated entities, invalid hierarchical relations, and inconsistent organizational principles, which undermine structural quality and reproducibility. We propose a new method named TIGA (**T**axonomy **I**nduction with Tool-**G**rounded **A**gents), a knowledge-engineering architecture that formulates taxonomy induction as an iterative decision process over an explicit state and constrained action space. The architecture combines executable taxonomy-editing tools, a short-term interaction memory that records tool calls, rationales, and outcomes, and a runtime-adaptive organizational policy that the agent revises during inference; an optional global reviewer further checks the final taxonomy against policy and candidate coverage. Across four benchmark taxonomies and two LLM backbones, TIGA improves structural quality over prompting-based baselines on most evaluated dataset–backbone configurations, with the largest gains in recall and F1, while incurring higher inference cost due to fine-grained tool interaction. An ablation study quantifies the contribution of policy adaptation, interaction memory, and global review to taxonomy quality. From a knowledge-based systems perspective, our results characterize tool grounding and runtime policy adaptation as a quality–cost trade-off for reliable LLM-based taxonomy induction in structured knowledge systems.

**Keywords:** Taxonomy induction; Agentic LLM systems; Runtime-adaptive policies

## Repository Scope

This repository provides the TIGA source code and configuration for preparing four benchmark datasets, executing deterministic experiment matrices, and evaluating generated taxonomies with edge, ancestor, and entity precision, recall, and F1 metrics. It does not contain benchmark data, credentials, model responses, or experiment outputs. External data is downloaded from pinned sources and verified before use.

## Requirements

- macOS or Linux
- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) (the lockfile was generated with uv 0.7.9)
- Network access for the first data preparation and for hosted model calls
- An API key for the model configured in TOML

## Quick start

Install exactly the dependencies recorded in `uv.lock`:

```bash
uv sync --locked
```

Download, verify, and transform all benchmark data:

```bash
uv run tiga prepare-data --config configs/reproduction.toml
uv run tiga validate-data --config configs/reproduction.toml
```

Create an ignored local `.env` and set `OLLAMA_API_KEY`. An existing shell variable takes precedence over the file:

```bash
cp .env.example .env
```

Then run the configured matrix:

```bash
uv run tiga run --config configs/reproduction.toml
```

The default reproduction matrix contains 735 model-driven cases: 147 benchmark records repeated five times. A model may make multiple API calls per case. Check provider costs and quotas before starting it.

For a one-record smoke test, make an ignored local configuration and change the matrix to one repetition and one record:

```bash
cp configs/reproduction.toml configs/local.toml
```

```toml
[matrix]
prompt_variants = ["no_policy"]
reviewer_enabled = [false]
repetitions = 1
record_limit = 1
```

Then run:

```bash
uv run tiga run --config configs/local.toml
```

### Live example

The animation below shows the policy and taxonomy being updated during a
one-record smoke test.

![TIGA local smoke test with live policy and taxonomy updates](assets/live-example.gif)

## Configuration

`configs/reproduction.toml` is the canonical experiment configuration. `configs/openai-compatible.example.toml` shows the alternative OpenAI-compatible provider. TOML is validated strictly: unknown fields, duplicate matrix values, invalid URLs, and unsupported providers fail before an experiment begins.

Paths are resolved relative to the configuration file. Credentials are read only from the environment variable named by each model's `api_key_env`; secret values do not belong in TOML. The CLI loads the first `.env` found next to the selected TOML or at the nearest parent project root. Existing process environment variables take precedence over `.env` values.

`model` and `base_url` may reference non-secret configuration from the environment with `${VARIABLE_NAME}`. For Azure OpenAI's v1 API, use the `openai_compatible` provider with `model = "${AZURE_OPENAI_DEPLOYMENT}"`, `base_url = "${AZURE_OPENAI_ENDPOINT}"`, and `api_key_env = "AZURE_OPENAI_API_KEY"`. The endpoint must end in `/openai/v1`.

Models that require OpenAI's Responses API can set `use_responses_api = true`. Omit `temperature` when the endpoint does not support that sampling parameter; configurations that specify a numeric temperature retain the existing behavior.

Supported matrix axes include:

- Providers: `ollama_cloud`, `openai_compatible`
- Prompt variants: `baseline`, `no_few_shot`, `no_tool_history`, `no_policy`
- Reviewer: enabled or disabled
- Repetitions and an optional per-dataset `record_limit`

## Data

The preparation command creates JSON Lines files at `dataset/processed/<benchmark>/test.json`. Every record has a root, an entity list, and directed parent-child relations. Source URLs, source checksums, expected output checksums, transformations, rights notes, and the SemEval citation are documented in [dataset/README.md](dataset/README.md).

A valid cached source is reused without network access. Missing sources require their pinned upstream URL to remain available. Raw and processed data are intentionally excluded from Git.

## Outputs

By default, each invocation creates an isolated, timestamped directory (`--run-id` can assign a custom name) with this structure:

```text
outputs/
└── run-<timestamp>-<suffix>/
	├── resolved-config.json
	├── data-manifest.json
	├── results.csv
	└── workspaces/
		└── wordnet/
			└── repetition-0000/
				└── explosion/
					└── current/
						├── policy.md
						└── taxonomy.md
```

`resolved-config.json` records the validated experiment setup, while `data-manifest.json` identifies the exact prepared datasets. `results.csv` is the primary result table: it contains one row per matrix case and is flushed immediately after completion or failure. Case workspaces are grouped by dataset, zero-based repetition, and root node. The `workspace_path` column gives the exact location relative to the run directory. If a root name is not unique within the same dataset and repetition, as in DBLP, its directory receives a `--record-XXXX` suffix based on `subgraph_index`. Multiple matrix variants of that same record receive an additional `--case-XXXX` suffix. The workspace contains the final generated hierarchy in `taxonomy.md` and the agent's final, possibly empty taxonomy policy in `policy.md`. A failed case can contain a partial last state.

After a run, the CLI prints compact Edge, Ancestor, and Entity F1 tables averaged by dataset across all repetitions and by dataset/repetition. The `Success` column reports contributing successful cases over all attempted cases; failed cases are not assigned artificial zero scores.

This small standard-library example reads the first result and its taxonomy:

```python
import csv
from pathlib import Path

run = sorted(Path("outputs").glob("run-*"))[-1]
with (run / "results.csv").open(encoding="utf-8", newline="") as results_file:
	result = next(csv.DictReader(results_file))

case = run / result["workspace_path"] / "current"
print(result["status"], result["eval_f1_edge"])
print((case / "taxonomy.md").read_text(encoding="utf-8"))
```

A case succeeds only when the agent invocation completes and the resulting taxonomy contains every expected entity exactly once, with no unexpected entities. Quality metrics are computed only for successful cases. Failed cases are recorded and do not discard previously completed rows. The output directory is excluded from Git because it can contain large model-generated artifacts.

## Reproducibility boundary

The repository pins Python dependencies, source revisions or snapshots, source bytes, preprocessing behavior, matrix ordering, and run metadata. These controls reproduce the inputs and execution procedure.

Hosted LLM experiments are not guaranteed to be bit-for-bit deterministic. A provider can update a model behind an unchanged identifier, tool-call behavior can vary, and `temperature = 0` does not guarantee deterministic responses. Exact numerical reproduction therefore also requires access to the same model revision and provider behavior. The repository currently does not bundle a reference result table or model responses against which a rerun can be compared.

## Development

Run the network-independent test suite:

```bash
uv run python -m unittest discover -s tests -v
```

Check the lockfile and build both distributions:

```bash
uv lock --check
uv build
```

Optional dependencies are separated from the execution core:

```bash
uv sync --locked --extra tracking
```

The `tracking` extra installs MLflow. When `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PROJECTNAME` are set, runs are sent to the corresponding DagsHub project; otherwise MLflow uses its configured default store. Tracking is disabled in the canonical configuration.

Enable completed-case tracking and optional LangChain/LangGraph agent traces in a local configuration:

```toml
[tracking]
backend = "mlflow"
experiment_name = "tiga-reproduction"
log_traces = true
```

The MLflow backend records the completed case outcome, matrix parameters, hashes of all effective prompts, quality metrics, token and API-call counts, elapsed time, and workspace artifacts. With `log_traces = true`, MLflow additionally traces the main agent, reviewer, model calls, and tool calls. Traces may contain complete prompts, model responses, batch terms, taxonomy state, and tool inputs or outputs; enable them only on an appropriately protected tracking server. A missing tracking extra fails before the first case starts. A later case-logging failure is reported but does not change the completed outcome or its `results.csv` status.

## Repository layout

- `configs/`: strict experiment configurations
- `src/tiga/`: CLI, configuration, experiment runner, metrics, and workspace persistence
- `src/tiga/agent/`: taxonomy-agent factory, prompts, middleware, and reviewer
- `src/tiga/data/`: benchmark download, validation, and transformation
- `tests/`: network-independent unit and integration tests
- `dataset/`: data provenance documentation; generated data is ignored

## Citation

Use the metadata in [`CITATION.cff`](CITATION.cff) to cite this software, preferably together with the exact repository commit. The manuscript title and authors are recorded, but no publication venue or DOI is claimed until one is public. Cite the upstream benchmark sources separately as described in [dataset/README.md](dataset/README.md).

## License

Original code and documentation in this repository are licensed under the [MIT License](LICENSE). This license does not cover downloaded benchmark data, third-party dependencies, model services, or model-generated outputs. Those remain subject to their respective terms.
