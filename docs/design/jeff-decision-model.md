# Design: replacing the reasoning LLM step with the Jeff decision model

Status: proposal, not implemented. Branch `claude/project-thread-mevkgs`.
Diagram: [`tiga-jeff-architecture.drawio`](tiga-jeff-architecture.drawio) (page 1 is the current architecture, page 2 the proposed one).

## 1. Goal and hypothesis

Today every edit in TIGA comes from an LLM turn: the model reads the rendered state, reasons in text, and emits a tool
call (`add_category`, `remove_category`, `view_category_subtree`, `update_policy`) with free-text arguments and a
`rational`. One case can take dozens of such calls, each costing seconds and thousands of tokens.

Hypothesis: the edits TIGA needs are *choices*, not text. "Under which existing node does this term go?", "Is this
sibling actually a kind of the new term?", "Does this edge still hold?" can each be answered by a decision model that
scores a closed set of options in one forward pass (tens of milliseconds), with a calibrated confidence. If we factor
every tool call into such questions and let deterministic code apply the edit, we expect a large speed-up at similar
edge/ancestor/entity F1.

## 2. What Jeff is (as of December 2026)

Jeff is Firelex's open decision-model stack ([github.com/firelex/jeff](https://github.com/firelex/jeff),
[jeffhub.ai](https://jeffhub.ai)). Facts that drive this design:

| Property | Value | Consequence for TIGA |
|---|---|---|
| Output | A probability per option, the chosen option, a calibrated confidence, and `abstained` when below the function's threshold. **No text generation.** | No `rational`, no policy text, no free category names. Every argument must come from a menu we build. |
| Question types | `choice` (pick one of K labels), `noul` (yes/no probability), `score` (2–10 ordinal levels) | Placement = `choice`; restructuring/verification = `noul`; generality ordering = `score`. |
| Options per question | Capped per adapter (open v1.4 adapters range from 2 to 152 labels; the generic tool router takes 24); the legacy API accepts up to 255 | Never offer "all 150 nodes" at once. Descend the tree level by level and chunk wide levels to ≤ 24 options. |
| Base model | `jeff-base` v1.4 (0.8B, ~1.7 GB download); earlier releases shipped 0.8B and 2B variants on Qwen3.5 and Gemma4, Apache-2.0 weights | Runs locally on one GPU or Apple silicon. |
| Latency | Tens of ms per decision on GPU / Apple silicon (e.g. 22 ms RTX PRO 6000, 28–74 ms M-series), ~0.5 s on a 32-thread CPU | A GPU or Mac is needed for the speed claim; CPU-only is not much faster than a hosted LLM. |
| Interfaces | Python SDK `jeff-sdk` + `jeff-runtime[cuda|mac]` (Python ≥ 3.13), local engine over a Unix socket, HTTP server `jeff-server` with `POST /v1/decide` (catalogue functions) and the legacy `POST /v1/systemone` (any ad-hoc choice/noul/score question against the base), hosted API `api.jeffhub.ai` | TIGA (Python ≥ 3.11) talks to Jeff over HTTP, so the SDK's Python 3.13 requirement does not leak into TIGA. |
| Adaptation | Per-task adapters on the shared base, calibrated per function at a target precision; an "adapter factory" builds adapters from a description plus a teacher LLM; published results show large gains from task fine-tunes (e.g. 31.7% → 95.8% on a navigation task) | Zero-shot first; a TIGA adapter trained on oracle data from gold taxonomies is the main lever for quality. |
| Known weakness | Weaker than LLMs on multi-step reasoning (BBH, JudgeBench) | Keep each question one-step; push multi-step logic into the controller. |

Sources: [firelex/jeff README and docs/operating.md](https://github.com/firelex/jeff),
[ai-tldr.dev/models/jeff](https://ai-tldr.dev/models/jeff/), [Pydantic AI decision models](https://pydantic.dev/docs/ai/models/decision/),
[LLM-as-Jev (arXiv 2610.02076)](https://arxiv.org/pdf/2610.02076).

> Assumption to confirm: "Jeff" in this project means this Firelex model family. If it refers to something else
> (an internal model, or the generic role "decision model"), sections 2 and 6 change; sections 3–5 stay valid for any
> Jev-style decision model behind `/v1/systemone`.

## 3. Why the current loop cannot be swapped one-to-one

| Current LLM action | Arguments | Problem for a decision model |
|---|---|---|
| `add_category(parent_id, category_name, rational)` | parent from up to ~150 nodes, name from the batch, free text | Too many options in one question; `rational` is text |
| `remove_category(category_id, rational)` | node id, free text | Removal deletes the **whole subtree**; it is mostly used as the first half of a "restructure" (remove, then re-add) |
| `view_category_subtree(category_id, rational)` | node id | Exists only because the LLM's context is limited; a controller can render any view itself |
| `update_policy(content)` | free text | Text generation; impossible for Jeff |
| Reviewer `g_φ` | free-text feedback + `remove_category` | Text generation |
| Trimmed tool memory `M_i` | rationales | No rationales exist any more |

So the agent loop is replaced by a **controller** (plain Python) that owns the state and decides *which question to ask
next*; Jeff only answers closed questions. Every free argument is either chosen from a menu the controller builds, or
derived deterministically.

## 4. Proposed architecture

```
          ┌───────────────────────── Controller (deterministic Python) ──────────────────────────┐
 v0, V0 → │ 1 Initialise   T0 = {v0}, queue = order(V0)                                           │
          │ 2 Next term    v = queue.pop()                                ── optional Jeff score  │
          │ 3 Place        u = v0; repeat: Jeff.choice(children(u) ∪ {HERE}) until HERE  → parent │
          │ 4 Adopt        Jeff.noul("is s a kind of v?") for each sibling s → move s under v     │
          │ 5 Apply        T.add_child / T.move_node, append decision log                        │
          │    (loop 2–5 until queue empty)                                                       │
          │ 6 Repair pass  Jeff.noul("is c a kind of parent(c)?") per edge → detach & re-place    │
          │    (≤ k passes, until no change)                                                     │
          └──────────────┬──────────────────────────────────────────────┬───────────────────────┘
                         │ state + question (HTTP, /v1/systemone)        │ low confidence / abstain
                         ▼                                               ▼
                 Jeff (base or TIGA adapter)                    optional LLM fallback (existing model)
```

### 4.1 State

`S_i = (T_i, V_i, D_i)`: taxonomy, remaining terms, and a decision log `D_i` (question, options, probabilities,
confidence, chosen, latency, who decided). `D_i` replaces the tool-call memory `M_i` for analysis, but it is **not fed
back** to the model: the current tree already encodes all past decisions, and each question is self-contained.

### 4.2 Decision primitives

All questions go to Jeff as `{state, questions}` with the root/domain fixed first in `state` (so Jeff's prefix cache
can reuse it) and the changing part last.

| # | Primitive | Jeff type | State shown | Options | Replaces |
|---|---|---|---|---|---|
| P1 | **Order** (optional): how general is term *v* within domain *v0*? | `score` (5 levels) | root, term | very general … very specific | LLM's implicit ordering |
| P2 | **Place**: where does *v* belong below *u*? | `choice` | root, path from root to *u*, term *v*, each child of *u* with up to 3 of its own children as hints | `HERE` (direct child of *u*) + children of *u* (≤ 24 per question; wider levels are chunked into a knock-out tournament of ≤ 24) | `add_category.parent_id` |
| P3 | **Adopt**: is sibling *s* a kind of *v*? | `noul` (several questions in one request) | root, *v*, parent, *s* | yes / no | `remove_category` + re-`add_category` (restructure) |
| P4 | **Verify**: is *c* a kind of its parent *p*? | `noul` | root, path to *p*, *c* | yes / no | reviewer `g_φ` and its `remove_category` |

`category_name` needs no decision: the controller takes the next term from the queue, so hallucinated or duplicate
names become impossible by construction (today `ToolMonitoringMiddleware` has to reject them).

### 4.3 New edit primitive: move instead of remove

`TaxonomyTree` gets `move_node(node_id, new_parent_id)` (reparent with the whole subtree, refusing cycles).
Restructuring becomes a move; nothing is ever lost. "Remove" survives only inside the repair pass as *detach and
re-place*: the node (with its subtree) is lifted out and P2 runs again from the root.

### 4.4 Correctness with a perfect oracle

With a perfect decision oracle, placement (P2) plus sibling adoption (P3) reconstructs the gold tree **exactly for
any insertion order**: the invariant "T_i is the gold taxonomy restricted to the inserted terms" is preserved by every
step. A scratch simulation over 2,000 random gold trees (5–150 nodes, random insertion orders) reproduced every gold
tree exactly, with about 3.2 Jeff requests per term. This becomes a unit test with a fake oracle client (section 7), and
it means every remaining error in a real run is a Jeff decision error, which the decision log makes measurable per
primitive.

### 4.5 Confidence, abstention and the LLM fallback

Each decision returns a confidence. Three run modes, as a new matrix axis `strategy`:

- `llm_agent`: today's agent, unchanged (baseline).
- `jeff`: every decision by Jeff; on abstain take the arg-max anyway and log it.
- `jeff_llm_fallback`: on abstain (confidence below the calibrated threshold) ask the configured LLM **only that one
  question** with the same menu (a structured-output call), and log `decided_by = llm`. The escalation rate is the
  key "how much do we still need the LLM" number for the paper.

Optional robustness knobs: `orders = 2` (Jeff asks twice with options reversed and averages, removing position bias,
at twice the cost) and `beam_width = 2` for P2 when the top-two margin is small.

### 4.6 Policy and reviewer

Jeff cannot write a policy. Proposed handling:

- Default: no policy (`policy_mode = "none"`). This matches the current reproduction setting (`no_policy`).
- Ablation `policy_mode = "llm_seed"`: one LLM call at the start drafts a policy from `v0` and `V0`; the controller
  passes it as a fixed `state` field to every Jeff question. One LLM call per case instead of dozens.
- The LLM reviewer is replaced by the repair pass (P4). The existing reviewer could still run once at the end as an
  ablation, but then the run is no longer "decision model only".

### 4.7 Expected cost

Per term: about `depth + 1` requests (P2 per level, one batched P3), plus one P4 sweep over all edges per repair pass.
For a 150-term case that is roughly 500–900 decisions. At 30–70 ms each on a GPU or Apple silicon, that is about
15–60 s per case and zero LLM tokens (except fallbacks). On CPU (~0.5 s per decision) it would be about 5–8 minutes,
so the speed claim needs a GPU, a Mac, or the hosted API. The current per-case wall time must be measured from an
existing `results.csv` for the comparison; this document does not assume a number.

## 5. Old vs new, element by element

| Current (page 1 of the diagram) | Proposed (page 2) |
|---|---|
| ① Initialise, `before_agent` renders task message | ① Initialise `T0`, build term queue (optional P1 ordering) |
| ② Assemble context `C_i` (system prompt, last *n* messages, task message) | ② Build one question: state rendered from `T_i` only, no history, no system prompt |
| ③ Decide: `π_θ` LLM, `a_i = π_θ(C_i)` | ③ Decide: Jeff `choice` / `noul` / `score`, `a_i = argmax p(·)` with confidence |
| ④ Act: `add`, `remove`, `policy`, `view` tools | ④ Apply: `add_child`, `move_node` (deterministic, always valid) |
| Environment `S_i = (T_i, V_i, P_i, M_i)` | `S_i = (T_i, V_i, D_i)`; `P_i` only in `llm_seed` mode |
| ⑤ Review gate: reviewer `g_φ`, ≤ *k* rounds | ⑤ Repair pass: P4 over all edges, detach and re-place, ≤ *k* passes |
| — | Escalation: low-confidence decision → LLM, logged |

## 6. Setting up Jeff

**Phase 0: zero-shot on the base model (no training).**

1. On a machine with an NVIDIA GPU or Apple silicon, install the Jeff runtime in its own environment
   (`pip install jeff-sdk "jeff-runtime[cuda]"` or `[mac]`, Python ≥ 3.13) and start the HTTP server with the base
   model only, or use the hosted API with `JEFF_API_KEY`.
2. TIGA calls `POST /v1/systemone` with `model = jeff-latest` (or the server's base name) and our own
   `choice`/`noul`/`score` questions. No adapter is required, because `/v1/systemone` accepts ad-hoc questions.
3. Measure accuracy per primitive on a dev split using the oracle (section 4.4 gives the correct answer for every
   question), plus end-to-end F1 and wall time.

**Phase 1: a TIGA adapter (expected to be needed for "same quality").**

1. Generate training rows by simulating the controller with the gold oracle on taxonomies **outside the benchmark**
   (for example WordNet noun subtrees not among the 114 test roots, Google product taxonomy branches outside the 10
   evaluation roots), with random insertion orders so P2/P3/P4 see realistic intermediate trees. Every simulated step
   yields a labelled row for free. Hard negatives come from wrong-but-plausible siblings.
2. Train one adapter `tiga.taxonomy` with four functions (`order`, `place`, `adopt`, `verify`) on `jeff-base` v1.4,
   either through Jeff's adapter factory or directly with Jeff's trainer on our own rows (the factory's built-in data
   path uses a teacher LLM; whether it accepts externally prepared rows has to be checked).
3. Calibrate each function's threshold at a target precision (e.g. 0.95) on a held-out calibration split; this
   threshold drives abstention and the LLM fallback.
4. Serve the adapter next to the base and switch `model` in the TIGA config. Leakage rule: no benchmark record may
   contribute training or calibration rows.

## 7. What changes in the codebase

New modules (`src/tiga/decision/`):

- `client.py`: `DecisionClient` protocol with `choose`, `verify`, `score`, plus `JeffHttpClient` (httpx over
  `/v1/systemone`, timeouts, retries, per-call latency) and `OracleClient` (answers from a gold relation list; used in
  tests and for training-data generation).
- `questions.py`: renders the state for P1–P4 and builds the question payloads; chunking for > 24 options.
- `controller.py`: the induction loop (order, place, adopt, apply, repair), escalation, decision log, stopping rules.
- `fallback.py`: single-question LLM escalation via structured output on the existing `ModelHandle`.
- `training_data.py` (Phase 1): oracle simulation that writes JSONL rows in Jeff's training format.

Changes to existing files:

| File | Change |
|---|---|
| `taxonomy.py` | Add `move_node`, `children`, `parent_of`, `path_to`, `find_by_name`; keep existing tools for the LLM baseline |
| `config.py` | New `DecisionModelConfig` (`[[decision_models]]`: `name`, `base_url`, `model`, `api_key_env`, `timeout_seconds`, `orders`, `beam_width`, `max_options`), `[decision]` section (`policy_mode`, `ordering`, `max_repair_passes`, `confidence_threshold` override); new matrix axis `strategy` (`llm_agent`, `jeff`, `jeff_llm_fallback`) and `decision_models`; validation that Jeff strategies name a decision model |
| `experiments.py` | `ExperimentCase` gains `strategy` and `decision_model`; `RESULT_COLUMNS` gain `strategy`, `decision_model`, `decisions`, `escalations`, `mean_confidence`, `decision_time_s`; case naming/suffixes include strategy |
| `runner.py` | `AgentCaseExecutor` dispatches on `strategy`: existing LangGraph path, or the decision controller; LLM tokens only counted for fallbacks/policy seed |
| `workspace.py` | Write `decisions.jsonl` next to `taxonomy.md`/`policy.md` |
| `agent/middleware.py` | `TokenUsageAccumulator` (or a sibling `DecisionUsage`) counts decisions, escalations, latency |
| `cli.py` | Summary tables split by strategy, add time and escalation columns; optional `tiga decision-check` that pings the Jeff server |
| `tracking.py` | Log decision metrics and attach `decisions.jsonl` |
| `providers.py` | No change for Jeff (HTTP client lives in `decision/`); fallback reuses `create_chat_model` |
| `configs/` | New `jeff.example.toml` (local server) and `jeff-hosted.example.toml` |
| `tests/` | `test_taxonomy_tree.py` (move, cycles), new `test_decision_controller.py` (oracle client reproduces gold trees for random orders; chunking; repair pass; escalation path with a fake client), `test_config.py` (new sections and axis) |
| `readme.md` | Section on running with Jeff and the GPU requirement |
| `pyproject.toml` | No Jeff dependency; `httpx` is already present through LangChain, but should be declared explicitly |

Unchanged: `data/`, `metrics.py`, and the whole LLM agent (it stays as the baseline).

## 8. Evaluation plan

Same records, same metrics, new axis:

```toml
[matrix]
strategy = ["llm_agent", "jeff", "jeff_llm_fallback"]
prompt_variants = ["no_policy"]
reviewer_enabled = [false]
repetitions = 5
```

Report per dataset: edge/ancestor/entity F1, wall time per case, decisions per case, escalation rate, LLM tokens.
Jeff is deterministic for a fixed input, so repetitions only differ if the insertion order is shuffled; use the
repetition index as the shuffle seed when `ordering = "shuffled"` to measure order sensitivity, which is itself a
result worth reporting.

## 9. Risks

- **Error compounding in greedy descent**: one wrong turn near the root misplaces a term and later terms that
  follow it. Mitigations: beam on low margin, repair pass, adapter training on intermediate trees.
- **Wide levels** (e.g. 20+ children under "armor plate"): tournament chunking adds calls and position bias; use
  `orders = 2` there.
- **Zero-shot quality** of a 0.8B model on fine semantic distinctions (WordNet hyponymy) may be well below a large LLM;
  Phase 1 is likely required for "same output".
- **Hardware**: the speed-up depends on a GPU/Mac or the hosted API; CPU numbers would undercut the claim.
- **Comparability**: the decision controller changes both the decider and the procedure; an extra ablation
  `llm_controller` (the same controller with the LLM answering each closed question) separates "faster model" from
  "better procedure". It is cheap to add because the fallback path already does this per question.

## 10. Open questions

1. Is "Jeff" the Firelex decision model described in section 2?
2. Which hardware will run Jeff for the experiments (NVIDIA GPU, Apple silicon, or the hosted API)?
3. Is dropping the policy acceptable for the Jeff runs, with `llm_seed` as an ablation, given the paper's focus on
   runtime-adaptive policies?
4. Is fine-tuning an adapter (Phase 1) in scope, and which non-benchmark taxonomies may be used for training data?
