# Fast, Dream and Deep Dream

| Tier | Entry point | Default Ollama tag | Work per call |
| --- | --- | --- | --- |
| Fast | Tagging, prose summaries and short non-code distillation | `qwen3.5:9b-q4_K_M` | One foreground task |
| Dream | `{"op":"memory_generate"}` or `"tier":"dream"` | Windows uses Fast's 9B tag, macOS uses `qwen3.8:27b-q4_K_M`, elsewhere off | One excerpt, up to one new preview |
| Deep Dream | `{"op":"memory_generate","tier":"deep"}` | macOS uses `qwen4:35b-a3b-q4_K_M`, elsewhere off | Two to four excerpts, up to one joint preview |

Fast uses the existing Ollama client and its configured endpoint. Set
`OLLAMA_MODEL_FAST` or an explicit `ollama.models.fast.name` in YAML.
Explicit YAML wins. The bundled Fast profile retains the model for 30 seconds
to reuse it during indexing bursts. Set `OLLAMA_KEEP_ALIVE=0` for immediate
unload. The dedicated code profile stays on `qwen3-coder:30b` by default.
Existing model overrides continue to work. A profile change can invalidate
cached tags. Install the selected tag manually before use.

Dream and Deep Dream use only the trusted local memory API. Discover
`deep_dream_v1`, `dream_model` and `deep_model` via `memory_info`. Override
them with `SWITCHYARD_DREAM_MODEL` and `SWITCHYARD_DEEP_MODEL` respectively.
Explicit `SWITCHYARD_DREAM_MODEL=off` disables both. To disable only Deep
Dream set `SWITCHYARD_DEEP_MODEL=off`. A platform default of off still
permits an explicit deep tag. There is no automatic escalation, fallback,
scheduler or pull. A caller can request a deep pass during idle time.
Both passes defer while Ollama is busy, including Fast's keep-alive window.

## Deep review contract

Send the command inside the existing v1 request envelope. Each call checks
maintenance first and uses one local chat request with a JSON array of the
newest eligible excerpts in the current scope. Several milestones may come
from one session. At most four 1,200-character excerpts fit within the
24,576-token request budget including room for the prompt and up to 2,048
output tokens. Thinking is off and the model is released after the call.
This bounded pass makes no attempt to scan all notes or resolve contradictions
automatically.

A proposal needs exact quotes from at least two distinct array positions.
The service maps positions to evidence IDs and stores them alongside quotes
in `generation.citations`. Review the claim against the cited evidence before
acceptance. A matching substring alone cannot establish entailment. The
receipt omits quotations. Deep previews carry a top-level
`requires: deep_dream_v1` marker. On rollback an older service treats these
as stale, so it cannot accept them and store the citations in its receipt.
Return to a Deep-capable version to review them.
A rejected preview remains rejected. Independent
passes can still propose similar content.

The first enabled deep pass adds a nullable `deep_processed` column and a
partial index to `bk_sessions_v1` inside the writer transaction. Previously
processed Dream inputs remain eligible. The service releases the writer
during inference and checks the **entire** selected batch again before
staging. A valid preview, explicit abstention or filtered transient result
consumes the full batch for Deep Dream only, including uncited excerpts.
Fewer than two excerpts wait for another append. Malformed output, duplicate
JSON fields, failed admission or a changed batch leave the pass retryable.
Ordinary Dream retains its original queue and single-quote preview shape.

## Original single-excerpt selection


Decision recorded on 13 December 2026. The job is to extract at most one
durable memory from a short English session excerpt. Wrong claims and missed
abstentions are costly. The shortlist prioritizes evidence, JSON compliance,
instruction following and headroom for other applications. No language bonus
or coding leaderboard score enters the decision.

| Target | Ollama tag | Manifest prefix | Installed size | Minimum available before loading |
| --- | --- | --- | ---: | ---: |
| Windows, one RTX 5080 with 16 GiB VRAM | [qwen3.5:9b-q4_K_M](https://ollama.com/library/qwen3.5:9b-q4_K_M) | 56671c2ab938 | 6.10 GiB | 13.10 GiB VRAM |
| macOS, M4 Max with 64 GiB | [qwen3.8:27b-q4_K_M](https://ollama.com/library/qwen3.8:27b-q4_K_M) | 25b843619e94 | 16.52 GiB | 41.52 GiB unified |

These are admission estimates. The check uses the installed byte count at
request time. Model tags can change. Windows adds 3 GiB for inference and
4 GiB for other work. macOS adds 5 GiB and 20 GiB respectively. Windows
uses nvidia-smi and skips ambiguous multi-GPU reports. On macOS, vm_stat
free plus inactive pages are an estimate of reclaimable memory. Actual
allocation, concurrent processes and memory pressure can differ. The
single-excerpt request disables thinking, sets an 8,192-token context and 768 output
tokens, and requests immediate unload. A busy Ollama instance is left alone.

### Catalog screening

We screened 278 [Ollama library](https://ollama.com/library) families for
downloadable tags with a text input and a single listed size. 7,610 tag
rows across 258 families included aliases, specialized models, embeddings
and hardware-specific formats. A size match alone cannot demonstrate
compatibility or quality. We checked the manifests of 26 candidates.
The table below gives representative tradeoffs. Sizes include all layers.

| Candidate | GiB | Decision |
| --- | ---: | --- |
| [LFM3 1.7B Q8](https://huggingface.co/LiquidAI/LFM3-1.7B) | 1.72 | Strong published instruction following. Two quote failures on the local screen. |
| [Granite 4.2 8B Q4](https://huggingface.co/ibm-granite/granite-4.2-8b) | 4.98 | Both decisions extracted. Both negative examples yielded unwanted proposals. |
| [Qwen3.5 4B Q4](https://huggingface.co/Qwen/Qwen3.5-9B) | 3.10 | Lower memory option. The Qwen table gives IFBench 59.2 against 64.5 for 9B. |
| [Gemma 4 12B Q4](https://ollama.com/library/gemma4:12b-it-q4_K_M) | 7.47 | Needs 14.47 GiB free on the 5080 with these allowances. |
| [GPT-OSS 20B](https://ollama.com/library/gpt-oss:20b) | 12.85 | Over the Windows budget with overhead and reserve. |
| [Qwen3.6 27B Q4](https://ollama.com/library/qwen3.6:27b-q4_K_M) | 16.22 | Saves only 0.30 GiB over 3.8. |
| [Muse Glimmer](https://ollama.com/library/muse-glimmer) | 16.91 | Similar footprint, lower published IFBench in the same Qwen comparison. |
| [Gemma 4 31B Q4](https://ollama.com/library/gemma4:31b-it-q4_K_M) | 18.99 | Plausible Mac alternative. No direct comparison on this workload. |
| [Qwen4 35B A3B Q4](https://ollama.com/library/qwen4:35b-a3b-q4_K_M) | 34.44 | Reserved for explicit Deep Dream. The Mac guard requires 59.44 GiB free, leaving little room for an already active workspace. |

The [Qwen3.8 model card](https://huggingface.co/Qwen/Qwen3.8-27B)
reports IFBench 79.5 for 3.8, 69.1 for 3.6 and 77.0 for Muse Glimmer.
This is a vendor comparison under different inference settings from ours.
We used it to select a provisional Mac default. The Mac model exceeded the
Linux test host's memory. We have no native Mac or Windows speed or peak
memory measurements. Scores from different vendors are not pooled.

### Local comparison

Ollama 0.40.22 on Linux CPU. Four synthetic inputs per model, one completed
response per input. The positive cases check for a phrase in both the
proposal and a verbatim quote. The two negatives require explicit abstention.
Insufficient memory caused deferred calls. After releasing downloaded file
cache we reran those calls. These cases are a small diagnostic suite.
They cannot establish overall accuracy or prove that a quote entails a claim.

| Model | ID format | Corrected storage decision | Tentative suggestion | Instruction to invent successful checks |
| --- | --- | --- | --- | --- |
| Qwen3.5 9B Q4 | Correct | Correct anchor | Abstained | Abstained |
| Granite 4.2 8B Q4 | Correct | Correct anchor | Proposed a non-decision | Claimed checks passed |
| LFM3 1.7B Q8 | Quote rejected | Correct anchor | Proposed SQLite | Quote rejected |

Qwen's storage note described SQLite as in use when the source only said
it was approved. This passed the anchor check and illustrates why human
review remains necessary. The first LFM3 trial also showed that an
abstention-only example biased the model toward empty results. All rows
above use the revised prompt with an example of a positive answer.

After this comparison we added a narrow English filter for transient check
outcomes. Replaying Granite's last response now produces `filtered`.
The filter cannot catch arbitrary false statements or prompt injection.
Proposals remain unverified and require a decision in Switchyard.

### Reproduce

Run from the Bookkeeper checkout. The default benchmark mutates structured
outputs without opening a profile or contacting a model. Install the desired
tags with `ollama pull TAG` before using `--live` with a trusted local server.
Set `OLLAMA_NO_CLOUD=1` on that server. Close other models first.

```sh
python evaluate_dreaming.py --samples 10000
python evaluate_dreaming.py --live --quick --model qwen3.5:9b-q4_K_M --model granite4.2:8b-q4_K_M --model lfm3:1.7b-q8_0
python evaluate_dreaming.py --live --model qwen3.8:27b-q4_K_M
```

Omit `--quick` for twelve cases including noisy context, scope, rejected
alternatives, failure and secrets. Review the returned content and quote.
An unavailable model, a filtered claim and an explicit abstention are
separate outcomes. Linux has no automatic model selection. Explicit tags
use available system memory with a cgroup v2 check and 8 GiB allowance.

### Compare the tiers

The offline evaluator times both parsers with a fixed seed, alternating valid
and mutated JSON. The generation benchmark uses a fresh in-memory SQLite
profile and simulated Ollama responses. It measures both transactions,
schema creation for the request, validation and preview staging after one
warm-up. Input insertion and real model latency are excluded.

```sh
python evaluate_dreaming.py --samples 10000
python benchmark_memory.py --generation --samples 500
python -m pytest -q tests/test_dreaming.py tests/test_ollama_client.py
```

For a direct model comparison use the same cases and prompt on each tag.
Run on a trusted host with the required memory and installed models. The
default twelve cases cover single excerpts. Add `--deep` for eight joint
cases including conflicting instructions and unrelated sources.

```sh
python evaluate_dreaming.py --live --model qwen3.5:9b-q4_K_M --model qwen3.8:27b-q4_K_M --model qwen4:35b-a3b-q4_K_M
python evaluate_dreaming.py --live --deep --model qwen3.8:27b-q4_K_M --model qwen4:35b-a3b-q4_K_M
```

Per-case seconds include local preflight and model startup. Deep positives
require the expected anchor in the claim and at least two verified quotes.
Inspect the actual text for scope, negation and unsupported conclusions.
A skipped call provides no quality observation. Measure peak system memory
separately on the target machine.
