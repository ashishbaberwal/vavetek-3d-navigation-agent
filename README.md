# Autonomous 3D Navigation AI Agent

A command-line agent that reads a scene JSON and a plain-English request, lets an LLM choose
tools in a loop, and writes a `result.json` that validates against `schema/result.schema.json`.

The LLM only **chooses tools**: which constraints changed, which planning strategy to try next,
when to stop. Deterministic Python computes every waypoint, length, clearance, validation
outcome, ranking, status and the explanation text. The LLM cannot pass any of those into the result.

Why: numbers produced by an LLM cannot be verified and change from run to run. Keeping all
geometry in tested code makes every reported number reproducible and validated. A model mistake
can waste attempts or misread a request (visible in `constraints_applied`), but it cannot put an
invalid route or an invented number into the result.

## How to run it (step by step)

You need Python 3.10 or newer (tested on 3.10, 3.12 and 3.13) and, for the agent runs, an
LLM endpoint that supports OpenAI-style tool calling. The tests need no LLM and no network.

**1. Get the code and open a terminal in its folder**

```bash
unzip nav_agent_submission.zip && cd nav_agent      # from the ZIP
# or: git clone https://github.com/ashishbaberwal/vavetek-3d-navigation-agent && cd vavetek-3d-navigation-agent
```

**2. Create a virtual environment and install the dependencies**

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Run the tests (offline, about 25 s)**

```bash
pytest                                 # expected: 109 passed
```

**4. Configure the LLM**

```bash
cp .env.example .env                   # Windows: copy .env.example .env
```

Open `.env` and fill in `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` for any OpenAI-compatible
endpoint: Token Harbor (the default URL) or a free one such as Groq, Google AI Studio, Cerebras,
Mistral, OpenRouter or GitHub Models (URLs in [Free providers](#free-providers)). For a local
Ollama instead, set `LLM_PROVIDER=ollama` and `OLLAMA_MODEL`.

**5. Check that the model can call tools**

```bash
python scripts/check_llm.py            # expected: "OK: tool call received: ping(...)"
```

It sends one message with one dummy tool (`ping`). Exit 0 = tool calling works, 2 = the model
answered in text only (choose another model), 1 = API or config error (the message says which:
bad key, unknown model, unreachable URL). It prints provider, host and model, never the key.

**6. Produce the four required results with one command**

```bash
python scripts/run_required.py         # writes results/result_A.json, result_B.json,
                                       # result_B_clearance.json, result_C.json
```

It runs the exact commands listed under [The four required runs](#the-four-required-runs), with a
fresh session file for the A → B → B-clearance chain, and prints each status and route summary.
`--out-dir other_folder` keeps the committed `results/` untouched. The script exits 1 if any run
ends with status `error` (for example no API key); the result files are still written.

**7. Ask your own questions**

```bash
python run.py --scene datasets/case_a.json --request "Plan a route but don't fly higher than 3 metres." --out my_runs/r0.json
python run.py --scene datasets/case_a.json --request "Find three routes." --out my_runs/r1.json --session my_runs/session.json
python run.py --scene datasets/case_a.json --request "A new box appeared from (2,6,0) to (3,9,6). Replan." --out my_runs/r2.json --session my_runs/session.json
```

Each run prints the status and explanation, writes the result JSON and a log in `logs/`.

**Troubleshooting**

| You see | Meaning and fix |
| --- | --- |
| `config error: LLM_API_KEY is not set` (or another variable) | `.env` is missing or incomplete; repeat step 4 |
| `authentication_failed, HTTP 401` | wrong key |
| `not_found ... HTTP 404` | wrong model name or `LLM_BASE_URL` (it usually ends in `/v1`) |
| `payment_required, HTTP 402` | the account or model needs credit |
| `connection_error, after 3 retries` | endpoint unreachable (network, or Ollama not running: `ollama serve`) |
| `not a chat completion (check LLM_BASE_URL)` | the URL answers, but it is not an OpenAI-compatible API |
| `check_llm.py` exits 2 | the model does not support tool calling; pick another `LLM_MODEL` |
| `ModuleNotFoundError` | the virtual environment is not active; repeat `source .venv/bin/activate` |

Every failure still writes a result file with `status: "error"` and exit code 0, so a broken
setup never looks like a successful run.

## Choosing the LLM provider

One setting switches the provider: `LLM_PROVIDER`. Each provider has its own variables,
so both blocks can stay in `.env` and the remote key is never sent to Ollama. There is no
provider-specific code: both use the same `openai` client, because Ollama also serves an
OpenAI-compatible `/v1` API.

```
LLM_PROVIDER=openai_compatible     # change only this line: openai_compatible or ollama

# OpenAI-compatible endpoint (Token Harbor, OpenAI, OpenRouter, vLLM, ...)
LLM_BASE_URL=https://tokenharbor.ai/v1
LLM_API_KEY=<your key>
LLM_MODEL=<a model that supports tool calling>

# Local Ollama (no key; OLLAMA_BASE_URL defaults to http://localhost:11434/v1)
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen2.5:7b            # any pulled model with tool support

LLM_TIMEOUT_SECONDS=60
```

The model must support OpenAI-style tool calling; run `python scripts/check_llm.py` after
every change. Variables already set in the shell take precedence over `.env`.

### Free providers

Any of these works with `LLM_PROVIDER=openai_compatible`; only `LLM_BASE_URL`, `LLM_API_KEY`
and `LLM_MODEL` change. The model names are examples: pick any model from the provider's list
that supports tool (function) calling, then run `python scripts/check_llm.py`.

| Provider | `LLM_BASE_URL` | Key from | Example `LLM_MODEL` |
| --- | --- | --- | --- |
| Google AI Studio (Gemini) | `https://generativelanguage.googleapis.com/v1beta/openai` | aistudio.google.com | `gemini-2.0-flash` |
| Groq | `https://api.groq.com/openai/v1` | console.groq.com | `llama-3.3-70b-versatile` |
| Cerebras | `https://api.cerebras.ai/v1` | cloud.cerebras.ai | `llama-3.3-70b` |
| Mistral | `https://api.mistral.ai/v1` | console.mistral.ai | `mistral-small-latest` |
| OpenRouter (free tier) | `https://openrouter.ai/api/v1` | openrouter.ai/keys | a model ending in `:free` with tool support |
| GitHub Models | `https://models.github.ai/inference` | a GitHub token with `models` permission | `openai/gpt-4o-mini` |
| Local Ollama | set `LLM_PROVIDER=ollama`, `OLLAMA_MODEL` | none | `qwen2.5:7b` (`ollama pull qwen2.5:7b`) |

The tool schemas use only the common subset of JSON Schema (no `additionalProperties`), because
some endpoints such as Google AI Studio reject the rest; argument names and values are checked in
code instead. Free tiers have rate limits: a 429 is retried up to 3 times with backoff, honouring
`Retry-After`.

## Run

```bash
python run.py --scene datasets/case_a.json \
  --request "Find three routes and recommend the shortest." \
  --out result.json [--session session.json] [--log logs/run.jsonl]
```

The exit code is 0 whenever a result file was written, including `infeasible` and `error` results.

### The four required runs

```bash
rm -f session.json
python run.py --scene datasets/case_a.json --session session.json \
  --request "Find three routes and recommend the shortest." --out results/result_A.json
python run.py --scene datasets/case_a.json --session session.json \
  --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json
python run.py --scene datasets/case_a.json --session session.json \
  --request "Now find the route with the greatest clearance among the feasible routes." \
  --out results/result_B_clearance.json
python run.py --scene datasets/case_c.json \
  --request "Find the shortest route from start to goal." --out results/result_C.json
```

Running these commands overwrites the committed files in `results/`.

To see tool retries in a real run, `--simulate-tool-failures N` makes the first N executions of
`generate_routes` raise (demo only). `results/demo_tool_retry.json` was produced with N = 2.
Its routes equal `result_A.json` because planning is deterministic; the two retries are the
`tool_retry` events of that run in `logs/sample_run.jsonl`.

### Results (real model: `deepseek-v4.1-flash-1017` via Token Harbor)

| File | Status | Routes (length m / min clearance m) | LLM tool calls |
| --- | --- | --- | --- |
| `results/result_A.json` | `ok` | 9.988 / 0.500, 9.988 / 0.500, 11.483 / 0.500 | generate_routes, finalize |
| `results/result_B.json` | `ok` | 9.988 / 0.500 (gap at y = 2.5), 9.988 / 0.500, 11.673 / 0.593 | update_constraints(obstacle_case=B, max_altitude=4), generate_routes, finalize |
| `results/result_B_clearance.json` | `ok`, ranked by clearance | 16.971 / 3.000, 12.124 / 1.500, 11.673 / 0.593 | update_constraints(preference=clearance), generate_routes(wide_clearance), finalize |
| `results/result_C.json` | `infeasible` / `WALL_SEPARATES_START_GOAL` | none | generate_routes (0 routes), check_feasibility, finalize |

Every pair of reported routes is distinct in both directions. Checked the way the rule states
it (0.02 m samples against 0.02 m samples), the smallest one-way separation is 1.779 m
(`result_B_clearance.json`, R2 to R1). `logs/sample_run.jsonl` holds all five runs, including a real `llm_retry` event
(a transient connection error that recovered), two `tool_retry` events and every validation outcome.

"Case B" in a request resolves to `case_b.json` in the folder of `--scene`. Only its obstacles
(and scene id) are taken; every other constraint from the session is kept. A request can also
add a single new obstacle ("a box appeared at (2,4,0)-(3,6,3)") or remove one by id.

## Test

```bash
pytest
```

All tests run offline with a stubbed LLM: no network, no `.env`, no key. A fixture makes
constructing a real `openai.OpenAI` client fail. They cover:

| Area | Tests |
| --- | --- |
| Successful run | case A gives `ok` with 3 distinct, ranked, re-validated routes |
| Session | case A, then "case B + 4 m", then "greatest clearance": constraints kept, the 1 m gap at y = 2.5 is found, clearance ranking |
| Invalid route | the straight line is rejected; a corner cut whose waypoints are valid but whose segment clips O1 is rejected; touching the clearance exactly is valid, 1e-5 m less is not |
| Infeasible scene | case C gives `infeasible` / `WALL_SEPARATES_START_GOAL`; a 0.9 m slot is proven infeasible, a 1.0 m slot is not |
| `not_found` | an impossible but unprovable distance limit uses all 12 attempts |
| Malformed input | missing key, string coordinate, bad JSON, missing file, corrupt session: `error` / `MALFORMED_INPUT`, exit 0 |
| Tool failure | a tool that fails twice recovers (2 `tool_retry` events); one that always fails gives `TOOL_FAILURE` after 3 retries |
| LLM failure | timeouts/429/5xx retried 3 times with 1 s, 2 s, 4 s backoff; 401/403/404/400 not retried; persistent failure gives `LLM_FAILURE` |
| LLM mistakes | text-only replies, unknown tool names and bad JSON are fed back; 3 in a row hand control to the guard |
| Secrets | a fake key never appears in the log, result or session files |
| Portable tool schemas | the tool schemas use no JSON Schema keywords that some endpoints reject |
| Provider switch | with both blocks of `.env.example` present, changing only `LLM_PROVIDER` switches endpoint and model, and the remote key is never used for Ollama |
| Obstacle changes | a new obstacle added by request is planned around (old routes that now hit it are dropped); removing it by id restores the scene; bad ids are fed back |
| Hostile inputs | deeply nested JSON, a 400-digit number, NaN, coordinates beyond 1e6 m, more than 200 obstacles and files over 5 MB give `MALFORMED_INPUT` |
| Large scenes | a wall plus 60 random boxes finishes in under 60 s; the fast pre-filtered segment check equals the exact one, including at clearance 0 |
| Distinctness | must hold in both directions: a route with an out-and-back spur is not distinct from the straight line |
| Robustness | unwritable log path, `--out` clashing with inputs, session files with wrong field types or huge numbers, a UTF-8 BOM, an endpoint returning HTML: each handled without losing the result or overwriting inputs |
| Explanations | ties between R1 and R2 are explained; constraint changes are listed; for `infeasible` the proof comes first |
| Schema | every result produced in the tests validates against `schema/result.schema.json` |

## Architecture

```mermaid
flowchart TD
    CLI[run.py: parse args] --> SC[scene.py: load + validate scene]
    SC -->|malformed| ERR[error result, exit 0]
    SC --> SES[session: keep earlier constraints, revalidate earlier routes]
    SES --> CFG[config.py: provider from .env]
    CFG --> LOOP[loop.py: LLM tool loop]
    LOOP <-->|messages + tool schemas / tool calls| LLM[llm.py: OpenAI-compatible client, 3 retries]
    LOOP --> TOOLS[tools.py: dispatch, argument checks, 3 tool retries]
    TOOLS --> UC[update_constraints]
    TOOLS --> GEN[generate_routes = 1 attempt]
    TOOLS --> FEAS[check_feasibility]
    TOOLS --> FIN[finalize: status from code]
    GEN --> PLAN[planner.py: nodes, edges, Dijkstra, alternatives]
    PLAN --> VAL[validator.py + geometry.py: whole-segment checks]
    FEAS --> PROOF[feasibility.py: conservative cell-grid proof]
    FIN --> RANK[ranking.py: distinct selection, ranking]
    LOOP -->|LLM stalls or loops| GUARD[guard: code finishes the plan]
    GUARD --> FIN
    RANK --> OUT[output.py: result, schema check]
    OUT --> FILES[result.json, session.json, logs/*.jsonl]
```

| Module | Job |
| --- | --- |
| `agent/scene.py` | Load and validate scenes; resolve "case B" to `case_b.json` |
| `agent/state.py` | Per-request task state, attempt budget (12) and tool-retry limit (3) |
| `agent/geometry.py` | Signed point-box distance; exact segment-box distance by ternary search (scalar and numpy) |
| `agent/validator.py` | Whole-route validation: structure, bounds, altitude, clearance per segment, length |
| `agent/planner.py` | Strategies `corner_graph`, `dense_grid`, `wide_clearance` |
| `agent/feasibility.py` | Infeasibility proofs |
| `agent/ranking.py` | Distinctness, ranking with ties, greedy distinct selection |
| `agent/tools.py` | Tool schemas, dispatch, retries, `finalize` status rules |
| `agent/loop.py` | System prompt, tool loop, guards |
| `agent/llm.py` | One client for every OpenAI-compatible endpoint, retries, `StubLLM` for tests |
| `agent/config.py` | `.env` settings, key masking |
| `agent/output.py` | Result building, schema check, session file, atomic writes |
| `agent/logs.py` | JSON-lines events with key redaction |

### Tools the LLM can call

| Tool | Arguments | What code does |
| --- | --- | --- |
| `update_constraints` | `preference`, `max_altitude`, `max_distance`, `clearance`, `obstacle_case`, `add_obstacles`, `remove_obstacles` (all optional) | Validates and merges the changes; revalidates routes already found |
| `generate_routes` | `strategy`: `corner_graph`, `dense_grid` or `wide_clearance` | Generates, validates and stores routes; counts one attempt |
| `check_feasibility` | none | Returns a proof of infeasibility or "unknown" |
| `finalize` | none | Selects distinct routes, ranks them, derives the status |

### How the core works

**Segment validation.** The signed distance from a point to a box is
`|max(q, 0)| + min(max(q), 0)` with `q = max(lo - p, p - hi)` per axis. It equals the
Euclidean distance outside the box and is negative inside. It is convex, so along a straight
segment it is a convex function of the position, and ternary search finds its minimum exactly up
to floating-point precision (100 iterations shrink the interval to about 1e-18 of the segment
length; the planner's vectorised variant uses 64, about 5e-12) instead of sampling.
A segment is valid when that minimum is `>= clearance - 1e-6`. The allowed space (bounds capped
at `max_altitude`) is a box, so bounds and altitude only need checks at the waypoints.

**Route generation.** Per axis, collect the start and goal values, the allowed-space limits,
every obstacle face pushed out by the clearance and by `clearance/sqrt(2)` (nodes on the rounded
zone around box edges), plus midpoints. Their Cartesian product, minus points too close to an
obstacle, gives the nodes. Two nodes are joined when the segment check passes (all pairs
for up to 400 nodes, otherwise 32 nearest neighbours). Dijkstra gives the shortest path; greedy
shortcutting removes zig-zags. More routes come from re-running Dijkstra with edges near earlier
routes made more expensive. `wide_clearance` binary-searches the largest clearance at which a path
still exists, then plans at that clearance and lower levels. Every path is rounded and validated
against the real constraints before it can become a route.

**Distinctness.** A route is sampled every 0.02 m. Two routes are distinct when each has a
sample at least 1.6 m (rule: 1.5 m) from the other route's exact polyline: the check must pass in
**both** directions, the strict reading of the rule. The distance to the exact polyline is never
larger than to its samples, so this is at least as strict as the rule.

**Ranking.** `shortest`: length ascending; `clearance`: minimum clearance descending. Values
within 0.001 m tie; then the other metric, then fewer waypoints, then waypoint order.

**Status.**

| Distinct valid routes | Proof | Attempts | Status |
| --- | --- | --- | --- |
| 3 | - | any | `ok` |
| 1-2 | - | 12 used | `partial` / `budget_exhausted` |
| 0 | yes | any | `infeasible` / `proven` |
| 0 | no | 12 used | `not_found` / `budget_exhausted` |
| < 3 | no | some left | `finalize` refuses once and suggests another strategy; a second call makes code spend the remaining budget |

**Infeasibility proof.** Reported only when (1) start or goal breaks a constraint, (2) the straight
line is longer than `max_distance`, or (3) start and goal are disconnected on a cell grid where a
cell is blocked only if all 8 corners are closer than the clearance to the same box. The signed
distance is convex, so its maximum over a cell is at a corner: a blocked cell contains no valid
point. A valid route would cross a chain of free cells, so if BFS over free cells (26-neighbour)
cannot reach the goal, no route exists. Case C's wall is proven this way.

### Failure handling

| Failure | What happens |
| --- | --- |
| Malformed scene or session | `error` / `MALFORMED_INPUT`, LLM never called, exit 0 |
| Missing LLM setting | `error` / `LLM_FAILURE` naming the variable |
| Timeout, connection error, 408/409/429, 5xx | Retried at most 3 times (1 s, 2 s, 4 s + jitter, `Retry-After` up to 10 s), then `LLM_FAILURE` |
| 400, 401, 402, 403, 404, 422 | Not retried: `LLM_FAILURE` |
| Unknown tool, unknown argument name, bad JSON, invalid value | Error message back to the LLM; state unchanged |
| Reply without a tool call | Reminder; after 3 consecutive unusable turns the guard finishes the plan in code |
| 20 turns without finalize | Guard finishes the plan |
| Exception inside a tool | Same call retried at most 3 times, then `TOOL_FAILURE` |
| Endpoint answers 200 but not with a chat completion (HTML page, wrong path) | `LLM_FAILURE` "not a chat completion (check LLM_BASE_URL)", not hidden by the guard |
| Log file cannot be written | Warning on stderr; the run continues and the result is still written |
| `--out` equals `--scene`, `--session` or `--log` | Refused before running (exit 2), so inputs are never overwritten |
| Our own result fails the schema | `error` / `OTHER` with the schema messages |

## Logs

Each run appends JSON lines to `logs/run-<UTC time>-<id>.jsonl` (or `--log`). Events:
`run_start`, `session`, `config` (key shown as `***`), `llm_call`, `llm_retry`, `llm_error`,
`llm_mistake`, `tool_call`, `tool_result`, `tool_retry`, `validation` (one per candidate, with
failed checks, length and clearance), `proof`, `decision`, `guard`, `run_end`.
`logs/sample_run.jsonl` is a committed sample.

## Assumptions

- The drone is a point; routes are straight segments between waypoints.
- `max_altitude` and the bounds together define a box of allowed space.
- Touching the clearance is valid (tolerance 1e-6 m). No extra safety padding is added, because
  case B's 1.0 m gap only works at exactly y = 2.5 with 0.5 m clearance.
- Waypoints are rounded to 6 decimals before validation, so the output contains exactly the
  route that was validated.
- After "use case B obstacles", `scene_id` becomes `B` because the active obstacles are case B's.
- In a session, constraints persist; attempts reset per request; routes from earlier requests are
  revalidated against the new constraints and stay in the candidate pool ("the greatest clearance
  among the feasible routes" refers to them).
- If a session is reused with a different `--scene`, the new scene's obstacles, bounds, start and
  goal are used, and the earlier changes to preference, altitude cap, distance limit and clearance
  are kept (logged as `session` / `new_scene`). Obstacles added by request belong to the old scene
  and are not carried over.
- With no obstacles the clearance is unbounded; it is reported as 1000.0 and the explanation says so.
- Requests can change preference, altitude cap, distance limit, clearance, the obstacle case, and
  add or remove individual obstacles. They cannot change start, goal or bounds.
- Input limits keep runs bounded: scene and session files up to 5 MB, at most 200 obstacles,
  coordinates within +/-1e6 m. Larger inputs give `error` / `MALFORMED_INPUT`.
- `partial` always uses `budget_exhausted`: we never claim to have proven that more distinct
  routes cannot exist.

## Known limitations

- Routes are the best among the generated candidates, not globally optimal. Corner nodes
  approximate the rounded clearance zone around box edges, so the shortest route may be slightly
  longer than the true optimum.
- Greedy distinct selection can miss a distinct triple that exists.
- The infeasibility proof is conservative: some impossible scenes (for example a distance limit
  between the straight-line length and the shortest detour) report `not_found`.
- The node count grows with the product of the axis values. Each graph is capped at 6,000 lattice
  points: with many obstacles, midpoints are dropped first, then edge-corner values, then face
  values are thinned. Large graphs use 32 nearest neighbours per node. Both can miss narrow
  passages in crowded scenes, which then report `not_found` or `partial`.
- The proof grid is capped at 64 cells per axis, so in large scenes thin separating walls may not
  be proven (reported as `not_found`).
- Distinct routes may share a corridor at different heights or offsets; they satisfy the
  1.5 m distinctness rule but are not always separate corridors. Some routes touch the floor
  (z = 0), which is allowed because bounds are inclusive and the floor is not an obstacle.
- The 3 m clearance in case B is the most any route can have: the start itself is 3 m from O1.
- The LLM can mis-read a request (for example miss a constraint). The code cannot detect that;
  the applied constraints are always listed in `constraints_applied` and in the log.
