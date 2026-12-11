# From Prompting to Acting: Taxonomy Induction with Tool-Grounded LLM Agents and Runtime-Adaptive Policies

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
- Strategies: `llm_agent` (default), `jev`, `jev_llm_fallback` (see below)
- Decision models: optional subset of `[[decision_models]]` names
- Repetitions and an optional per-dataset `record_limit`

## Decision-model runs (Jev)

Besides the LLM agent, TIGA can build a taxonomy with TypeSafe's Jev decision model. A deterministic controller asks Jev closed questions (which existing category is the parent of this term, is this node a kind of the new term, does this edge still hold) and applies the edits itself, one Jev request per term. The design, its rationale and the evaluation plan are in [docs/design/jev-decision-model.md](docs/design/jev-decision-model.md).

`configs/jev.example.toml` compares three strategies on the same records:

- `llm_agent`: the LLM agent described above.
- `jev`: every decision by Jev.
- `jev_llm_fallback`: decisions whose chosen-option probability falls below `decision.escalate_threshold` are asked once more, as the same closed question, to the configured LLM.

Set `TYPESAFE_API_KEY` in `.env` (Jev access is granted through TypeSafe's console) and pin a versioned model ID such as `jev-1.14.0`. Decision strategies ignore the prompt-variant and reviewer axes and run without a policy. The `oracle` decision provider answers every question from the gold taxonomy; it needs no API key and is useful as a smoke test (it should reach F1 1.0) and as an upper bound. Each decision-model case also writes `decisions.jsonl` next to `taxonomy.md`, and `results.csv` adds strategy, Jev request, token, escalation and probability columns. With `[tracking] backend = "mlflow"`, decision-model cases are logged like agent cases (parameters, metrics, `decisions.jsonl`, final taxonomy). With `log_traces = true`, each case also becomes one MLflow trace: a `decision_case` root span with the terms and the final taxonomy, and one `jev.systemone` child span per Jev request holding the exact state and questions sent and every answer with its probabilities. LLM fallback calls appear as LangChain spans in the same trace.

MLflow's tracking store is `[tracking] tracking_uri` if set, otherwise `MLFLOW_TRACKING_URI`, otherwise DagsHub when `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PROJECTNAME` are set, otherwise a local `mlflow.db` (view it with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`). A run checks an HTTP(S) tracking server before the first case and stops with a clear error if it does not answer within 10 s.

### Hybrid strategy (LLM reasons, Jev decides)

Plain Jev places terms without reasoning. The `hybrid` strategy keeps Jev for the routine decisions and uses the configured LLM only where reasoning pays off: one plan call per case (glosses for the terms, a top-level skeleton with scope notes, and placement guidelines, all added to Jev's context), batched resolve calls for the terms Jev is unsure about (the LLM picks from Jev's top candidates), and one review call for the edges Jev flags as doubtful. Resolved terms are fed back to Jev as precedents. Every component can be switched off in a `[hybrid_variants.<name>]` table, so `configs/hybrid.example.toml` runs the full ablation ladder:

```bash
uv run tiga run --config configs/hybrid.example.toml
```

It needs `TYPESAFE_API_KEY` and the LLM's key (`OLLAMA_API_KEY` for the default backbone). For a run without keys, use the `oracle` decision model and `reasoner = "oracle"` in each variant. `results.csv` adds `hybrid_variant`, `deferred` and `llm_calls`. The design is in [docs/design/hybrid-reasoning-decision.md](docs/design/hybrid-reasoning-decision.md).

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

## Repository layout

- `configs/`: strict experiment configurations
- `src/tiga/`: CLI, configuration, experiment runner, metrics, and workspace persistence
- `src/tiga/agent/`: taxonomy-agent factory, prompts, middleware, and reviewer
- `src/tiga/decision/`: Jev decision controller, Jev and oracle clients, question builders, and LLM fallback
- `docs/design/`: design documents and architecture diagrams
- `src/tiga/data/`: benchmark download, validation, and transformation
- `tests/`: network-independent unit and integration tests
- `dataset/`: data provenance documentation; generated data is ignored

## Citation

Use the metadata in [`CITATION.cff`](CITATION.cff) to cite this software, preferably together with the exact repository commit. The manuscript title and authors are recorded, but no publication venue or DOI is claimed until one is public. Cite the upstream benchmark sources separately as described in [dataset/README.md](dataset/README.md).

## License

Original code and documentation in this repository are licensed under the [MIT License](LICENSE). This license does not cover downloaded benchmark data, third-party dependencies, model services, or model-generated outputs. Those remain subject to their respective terms.
