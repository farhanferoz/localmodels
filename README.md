# localmodels

Hardware-aware local model serving, GPU-lease coordination and a model catalogue shape, extracted
from service_a, service_c and service_b, three research projects, so every project that runs
local models — a `llama-server` text model, or a PyTorch model of any kind in its own process —
shares one implementation.

**Torch-free on the managing side.** Hardware is measured through NVML, `nvidia-smi` and
`sysconf`/`sysctl`, never through `torch.cuda`, and the serving manager only starts processes and
exchanges JSON. A caller can depend on this package without pulling in a CUDA build meant for a
different accelerator; only a model server's own process imports PyTorch.

## How it fits the setup

localmodels is the model-serving and GPU-sharing layer of the
[claude-code-setup](https://github.com/farhanferoz/claude-code-setup) map. It runs beside Claude Code and does not
touch its configuration. The setup repository installs it from this repository with the command above.

## What it does

- `localmodels.hardware` — measures the host's device type and memory (never keyed on a card
  name) and reports it as a `HardwareReport`.
- `localmodels.hardware.available_memory(device)` — how much a new allocation on a device can get now. On a GPU
  that shares the host's RAM (such as a DGX Spark's GB10) it is the host's `MemAvailable`, by NVIDIA's guidance, because
  the driver's own free count (`cudaMemGetInfo`, `torch.cuda.mem_get_info`, nvidia-smi) leaves out the page cache and
  after a large file read reports far less than an allocation can get. Decide whether something fits from this, never
  from the driver's count.
- `localmodels.hardware.host_available_bytes()` — how much this process can allocate from the host's RAM: the
  machine's figure, or the room under its cgroup (version 2) memory limit when that is smaller, as in a container.
- `localmodels.params` — derives `llama-server` serving parameters (`n_gpu_layers`, `n_ctx`,
  `n_parallel`, recommended quantisation and size class) as a pure function of measured hardware,
  and classifies a serving tier with an operator-facing warning/recommendation.
- `localmodels.preflight` — one call answering "can this host run local models at all, and how
  should it be configured", with a `PreflightVerdict` distinguishing *runs slowly* from *cannot
  run any local GGUF at all*.
- `localmodels.lease` — a file-based, cooperative GPU lease: one JSON file per project in a
  shared directory, written atomically, so two projects sharing one GPU on a host can see who
  holds it and ask each other to yield. The file format is a contract shared with service_c's
  bash queue (`scripts/run_gpu_queue.sh`), which writes and reads it without depending on this
  package. `GpuLeaseClient` is the waiting side: it publishes its request, takes its turn in
  request order (holders and earlier waiters block, later waiters do not, so two waiters can never
  wait for each other), holds the lease while working and releases it.
- `localmodels.serving` — any local model in its own process and Python environment:
  `ModelServerProcess` starts a model server (one JSON message per line on its stdin/stdout,
  `protocol`), with deadlines and cancellation that kill its process group; `server` is the child's
  loop (`run`, `block_network`, `open_load`); `LazyRegistry` imports a model's implementation only
  when asked for, so each environment needs only its own model's libraries; `ModelHost` keeps one
  server warm on a shared GPU, holding the lease only while a model is loaded, unloading after an
  idle time and at once when another project waits. A server announces its localmodels version first and the
  manager refuses another version with a plain message (rebuild that model's environment; update the
  managing process before the model environments, because a newer server's `loaded` reply carries library versions that
  an older manager reads only if the version number differs, which 0.7.0 does); `require_device`
  refuses, in plain words, a model the machine's hardware cannot run, before anything starts. A model file on a
  network filesystem (NFS, SMB) is reported, since every cold start then reads it at network speed.
- `localmodels.serving.tune` — tuning a model: `run_tune` loads one fresh model server per candidate (a
  precision plus load options), times the same inputs on each, and compares every candidate's outputs with
  the first (the reference) through a quality check (`text_agreement`, `score_agreement`,
  `embedding_cosine`). It chooses the fastest candidate that agrees and fits in memory. `save_record` keeps
  the outcome per machine (`hardware_key`), `load_choice` reads it back, and `untuned_message` is the notice
  for a machine with no record. A tune is GPU work: submit it through the scheduler.
- `localmodels.pinned` — Hugging Face snapshots pinned to a commit with every file's SHA-256
  (`PinnedModel`, `PinnedFile`), fetched once (`fetch_snapshot`), hashed when pinned
  (`hash_snapshot`) and checked before use (`verify_files`); weights then load offline.
- `localmodels.pull.resolve_model_file(spec)` — one model file, pinned to `spec.revision`, served from the shared
  Hugging Face cache (`HF_HUB_CACHE`, default `~/.cache/huggingface/hub`): one copy per repository and revision for every
  project, never a copy on a network share. A download is hashed in full against `spec.sha256`; a cached file is checked
  by its blob's name, so a server start never re-reads gigabytes. `pull_model` (a copy in a models folder) is unchanged.
- `localmodels.stack` — what a result was made with, read without starting CUDA: `fingerprint()` (NVIDIA driver, CUDA
  version the driver reports, kernel, DGX OS, localmodels version) and `llama_cpp_build(binary)` (the commit llama.cpp
  embeds in `libllama-common.so`, read without running it). `LocalServerManager.stamp()` and `ModelHost.stamp()` return
  a `ServerStamp` (engine, build, model file and hash, layout or load options, host) to store with each result. A tune
  record carries the stack it was measured on, and `load_choice` warns when the driver, CUDA, kernel or DGX OS changed
  since (the choice still applies).
- `localmodels.atomic` — writes a reader never sees half-done: a file (`write_text_atomically`) or a
  whole directory (`replace_dir_atomically`).
- `localmodels.process` / `localmodels.launcher` — resolves the `llama-server` binary, builds its
  argv, and starts/stops/supervises one server instance per `LocalServerManager`. `Contention`
  lets a caller choose to refuse when another project holds the GPU, or wait for it.
  `MemoryGuards` (all off unless passed) adds a kill floor on available memory, a host reserve checked
  against the model's memory need before the load and the memory left after it, and the server's
  `oom_score_adj`. The need is `llama-fit-params --fit-print on`'s projection of the memory the server draws
  from (on a GPU that shares the host's RAM its GPU and host parts together; on a GPU with its own memory the
  GPU part; without GPU layers the host part), or, when the settings answer's record holds the peak its
  tune measured at the same context, slot count and pool, that peak if larger (D22).
- Layouts by role (opt-in): `derive_serving_params(device, total_mem_gb, role=ServingRole.INTERACTIVE)` (or `BULK`)
  lays `llama-server` out as one shared pool (`-kvu`) with 4 (interactive) or 16 (bulk) slots and a fixed context
  (`n_ctx_cap`, default 32,768), never derived from free memory (`localmodels rules show K1`, `K2`). Without a role
  the parameters, and so the argv, are exactly as before. Under the shared pool `min_slot_tokens` is checked as
  `n_ctx >= n_parallel * min_slot_tokens` before the start, since llama.cpp then reports the whole pool per slot.
- Stay-up mode (opt-in, default off): `Contention.STAY_UP` for a `LocalServerManager` (and `localmodels serve`), or
  `ModelHost(stay_up=StayUp(floor_gib, allowance_gib, oom_score_adj))` for a PyTorch model, keeps a model loaded while
  another project or slurm holds the GPU, instead of stepping aside. It never takes the lease; it registers in the
  lease directory's `resident/` folder (one file per service), which readers of the top-level lease files never open.
  It unloads when available memory falls below its floor (the kill floor and the OOM score are required) and when a
  quiet card is held, and loads again once memory is back to floor plus allowance and no card remains.
  `lease.QuietCard` is that card: a measurement (`run_tune(quiet_card=...)`, `run_bench(quiet_card=...)`) writes a
  request in `quiet/` and waits until every resident has unloaded. Records left by a dead process, or written before
  the last boot, are ignored and deleted. `localmodels lease status` lists residents and quiet cards when there are
  any.
- `localmodels.catalogue` / `localmodels.pull` — the shared shape of a model catalogue entry
  (`ModelSpec`), a `LicencePolicy` gate a caller applies to its own catalogue, and download/status
  helpers over the Hugging Face Hub. Catalogue *entries* are each caller's own data; this package
  never ships a *production* model list of its own (service_a's OSI-gated list and service_c's,
  including non-commercial detectors, each stay in their own repository). The one exception is
  `localmodels.setup.DEFAULT_CATALOGUE`, a small bootstrapping default so `localmodels setup`
  works standalone with no `--catalogue` given — pass `--catalogue` to override it entirely.
- `localmodels.backend` / `localmodels.bench` — detects which compute backend (`CUDA`/`Metal`/
  `Vulkan`/`CPU`) a `llama-server` build actually serves on (`--list-devices`, falling back to
  `ldd`), and runs/parses `llama-bench` for measured prompt/decode throughput.
- `localmodels.setup` / `localmodels.service` — the `localmodels setup`/`localmodels serve` CLI
  commands (below).

## Installing

Install it as a tool from a clone (it needs Python 3.12 or 3.13, and is not published on PyPI):

```
uv tool install --editable .
localmodels --help
```

To use it from another project, add the clone as a dependency, for example `uv add --editable /path/to/localmodels`.

`huggingface_hub` is a core dependency (Apache-2.0): `localmodels setup` needs it unconditionally
to download a model, not just the callers who use `pull_model` directly. It is declared as a range
(`>=0.26`, the oldest release carrying every call `pull.py` makes), never an exact pin: each
consumer's own lockfile pins it, and an exact pin here made the package unusable beside
`transformers`, whose every release requires `huggingface-hub<2.0` (found adopting it in service_c).

## CLI

```
localmodels setup [--role chat] [--models-dir DIR] [--catalogue FILE] [--yes]
                   [--llama-server-bin PATH] [--device OVERRIDE]
localmodels serve --config <toml>
localmodels lease {status,acquire,wait,begin-wait,admitted,release} --project NAME ...
localmodels rules {show KIND,check}
localmodels settings {show --model REPO (--revision REV | --file NAME) --kind KIND,check,tune,require}
localmodels llama {build --commit SHA,list,switch COMMIT,prune}
localmodels digest run [--source D12]
localmodels refresh {run,build,measure,status,engine-pull,engine-measure,engine-calibrate,same-client,sparkrun-compare}
localmodels engines {list,switch,pull,calibrate,approve,approvals,prune,measure,prompts,reap}
```

`localmodels setup` inspects the host, picks the largest OSI-licensed catalogue model for the
measured size class, downloads it (pinned to its recorded revision), checks the `llama-server`
backend, and benchmarks it under the shared GPU lease — one command, hardware-aware, idempotent,
and safe to run repeatedly. Without `--yes` (or under `--dry-run`) it stops before downloading or
benchmarking and shows the plan; every other step (hardware, model choice, backend detection) is
always real, so the plan is accurate.

**Pointing `setup`/`serve` at your `llama-server` build:** this package never guesses another
project's binary location (torch-free/host-agnostic by design — no card-name tables, no
hardcoded paths belonging to service_a or service_c). Resolution order: `--llama-server-bin
PATH` (setup) / a server binary in your `ServeConfig`, then the `$LLAMA_SERVER_BIN` environment
variable, then `PATH`. On a host where `llama-server` isn't on `PATH` (the common case — it is
usually a project-local build, not a system package), set one of the first two or the backend
check reports `FAILED` and `localmodels setup` exits non-zero, even under `--dry-run` — a
`FAILED` step means the command could not truthfully complete what it was asked, and `--dry-run`
does not change that meaning (matching service_c's own `setup.py`).

`localmodels serve --config <toml>` runs one configured server (`[server]` table: `host`, `port`,
`model_path`, `project`, `reserved_ports`, `contention`) under `LocalServerManager`/`supervise`,
restarting after a yield once the other project's lease clears. `deploy/localmodels.service` is a
systemd user-unit template.

`localmodels lease ...` gives the shared GPU-lease protocol's operations as a command with
documented exit codes (`0` ok, `2` another project's lease is live, `3` `wait` timed out; the lease directory
is `~/.local/state/gpu-lease` unless `GPU_LEASE_DIR` says otherwise), so a
caller that cannot import this package (e.g. a bash queue) can still speak the protocol. After
`begin-wait`, `wait` takes its turn in request order (`GpuLeaseClient`); without a waiting lease of
its own it waits for every other live lease, as before.

## Configuration

Every location is an environment variable with a default. A caller or a flag overrides each of them.

| Variable | Default | Meaning |
|---|---|---|
| `GPU_LEASE_DIR` | `~/.local/state/gpu-lease` | Lease directory shared by the projects on one GPU |
| `LLAMA_SERVER_BIN` | unset, then `PATH` | The `llama-server` binary |
| `LOCALMODELS_STATE_DIR` | `~/.local/state/localmodels` | Tune records, rule records and the settings store |
| `LOCALMODELS_LLAMA_HOME` | `~/cache/llama.cpp` | llama.cpp builds, one folder per commit |
| `LOCALMODELS_LLAMA_CHECKOUT` | `~/dev/llama.cpp` | The reference llama.cpp checkout |
| `LOCALMODELS_REFRESH_DIR` | `~/cache/localmodels/refresh` | Run folders of `refresh` |
| `LOCALMODELS_SPARKRUN_ROOT` | `~/cache/localmodels/sparkrun` | Pinned sparkrun checkouts |
| `LOCALMODELS_HL5_DIR` | `~/cache/localmodels/hl5` | Judge prompts that the digest check D16 reads |
| `LOCALMODELS_SUBMIT` | `~/dev/turing/preflight/slurm/submit.py` | The slurm submit script that a re-tune runs |
| `LOCALMODELS_RETUNE` | unset (on) | Any value but `on` stops the automatic re-tune. It is off under pytest unless set to `on` |
| `HF_HUB_CACHE` | `~/.cache/huggingface/hub` | Hugging Face cache that models are served from |

## Rules and llama.cpp builds

`localmodels rules show K2` prints the measured rule for one kind of workload (K1 interactive text generation to K11
picture generation; `src/localmodels/rules.md`): the rule, its evidence, the stack it was measured on (a `stamp:` line) and
a benchmark recipe, then the newest digest lines for that kind. `localmodels rules check` compares every stamp with
this host and the current llama.cpp build and exits 1 when a stamped component changed, naming the rules to re-measure;
it also lists stamps that do not name the models they were measured on (`model=`).

`localmodels llama build --commit SHA` compiles one llama.cpp commit on the CPU into `~/cache/llama.cpp/builds/<commit>`
(`LOCALMODELS_LLAMA_HOME` moves it), with the CMake options of the build in `~/dev/llama.cpp/build`. `llama list` shows
the builds, which is `current` and which projects name each (`builds/users.toml`); `llama switch COMMIT` moves `current`
only when that build's `comparison.json` (from the K1-K3 recipes against the current build) records a pass; `llama
prune` deletes builds that are neither current nor named.

## Measured settings

`localmodels.settings.lookup(model, kind, ...)` answers what to load a model with on this machine and how far to trust
it, from a tune record in `~/.local/state/localmodels/settings` (`$LOCALMODELS_STATE_DIR` moves it), else the written
rule of the kind, else the caller's default. Only a record is `tuned`; a record whose stack or llama.cpp build changed
is `stale` and stays in use; a rule measured on this model is `rule`; a rule measured on other models only is
`rule-other-model` and changes nothing (the caller's default stays). `explicit=` settings are never overridden (`options` key by key). A model is identified by its files, or a 40-character revision,
or an announced path; a repository alone is refused. The caller's `libraries={"torch": ...}` are compared with the
ones the record names. The store is never a reason for a load to fail: a bad or newer file is treated as absent and announced
(`answer.announce(log)`). The module is imported on demand; `import localmodels` does not load it.
`localmodels settings show --model REPO --revision REV --kind K6` (or `--file NAME`) prints one answer and loads nothing; `settings check` lists the
stored records that are stale on this host and exits 1 when any is.

An answer without a record says so: a quick or throwaway test (up to 1 h) can go ahead, while a longer run, or production use, first
passes `localmodels settings require --model REPO --revision REV --kind K6 --engine pytorch --hours 4 [--production] [--reason TEXT]`.
It exits 0 for a quick test, for a model with a record here (a stale one included), and for a job whose `--reason` says why the model
cannot be measured first; `--production` asks for a record or a reason however short the job is. Otherwise it exits 1 and names the tune
to run (or the one already queued) or, for work no tune here covers (pictures, speech, training, a container engine), how to file your own measurement
(`localmodels.settings.adopt`). Each decision is a line in `~/.local/state/localmodels/settings/gate.jsonl`. It works as the
`--check` of slurm's `submit.py` and `urgent.py` (one command: a job with a check of its own calls it from that script), although a
check runs with the GPU hidden; from a check it queues no tune.

A study that must not change mid-way passes `pin=Path("study/settings-pin.json")` to `lookup`: the first lookup of each model,
kind and engine writes its answer into that file, later lookups return it as `pinned` whatever the store says now (`explicit=`
still wins, a pinned answer queues no tune, and the stamp keeps the status the pinned settings had); a pin file that cannot be
read or written is never replaced, the answer comes back unpinned and `pin_problem` says why. To attach the decision to a result,
pass the answer to `LocalServerManager.stamp(settings=answer)` or `ModelHost.stamp(settings=answer)`, or build the stamp of an
in-process load with `answer.server_stamp(model_path, build)`; it appears as `ServerStamp.settings`.
To start a llama-server with an answer, pass `LocalServerManager(settings=answer)` (or set `settings_request` in the `serve` config): it
adds `-ub` and the speculative-decoding flags, each as a group the caller's own `extra_flags` or `extra_env` win (the stamp lists it as
`overridden`), checks memory at that `-ub` and with the draft model, and restarts a running server whose arguments differ instead of adopting it
(unless another project's lease holds that port). The command line the server runs is `build_args(..., manager.effective_flags)` (the caller's `extra_flags` and the answer's flags) and then the prompt-cache cap below, not `manager.extra_flags`.
On a GPU that shares the host's RAM (a DGX Spark's, found by `available_memory`), `LocalServerManager` also passes `--cache-ram` = available memory
minus the model's memory need (above) minus the guards' `host_reserve_gib` and `kill_below_gib` together (the reserve stays free above the floor for what the need misses, D22), between 0 and llama.cpp's own
8,192 MiB (0 when the projection cannot be made and no host reserve is set; the start is refused when one is); a GPU with its own memory, a server
without GPU layers, and a caller's own `--cache-ram` or `LLAMA_ARG_CACHE_RAM` keep llama.cpp's default or the caller's value (D20). The cap is logged,
stamped in `layout.extra_flags` (for an adopted server too), and is no part of a running server's identity: a server whose cap differs is adopted, not restarted.
On that same GPU, a model that does not fit with its host-side weights counted (the `Host` row's model column of `llama-fit-params`) but fits with them left out is started with `-lm mmap`, and its need then leaves those weights out (D30).
Why: llama.cpp's default `-lm auto` turns mmap off on a device without mmap support, so on a DGX Spark the host-side weights are copied into anonymous memory; under `mmap` they stay file pages in the page cache (Qwen3.8-Flash-Next: 26.8 GiB less). Inside a slurm job the job's `--mem` (`SLURM_MEM_PER_NODE`) binds too: a model that would hold more than the job asked for gets `-lm mmap` when that fits, since the site's memory guard stops a job over its ask whatever the machine has free (the ask never refuses a start by itself). A model that fits keeps its default start, a caller's own `-lm` or `LLAMA_ARG_LOAD_MODE` wins (`mmap` leaves the weights out of the need, any other mode counts them), and a refusal states the need at both modes.
A tune's measured peak (`MeasuredPeak.layout.load_mode`, "" for the default) is used only at the load mode of the start; the `-lm mmap` the manager adds is, like the cap, no part of a running server's identity.
`python -m localmodels.llama_tune --help` is the tune that makes such a record (the recipe command for llama.cpp; run it through slurm,
never by hand on the card). It measures the reference first, then `-ub` (`llama-bench`, then a teacher-forced `llama-perplexity` check
against 512 with a restart control; only for prompts of at least 512 tokens), the speculation candidates you declare and, with your own
`--quality-command`, other quantised files, each with the server's own peak memory from `nvidia-smi`. Every llama.cpp program it runs that loads the model (llama-bench, llama-perplexity) starts with the servers' OOM score and under the same memory watchdog, killed below the 10 GiB floor; any such kill ends the tune (D22). It keeps to `--soft-limit-s` by
starting the most valuable candidate first and skipping what would not fit, adopts a candidate only past a 5 % speed margin with every check
passed, and writes `record.json` and its measurements to `--run-dir` (a local folder outside `~/dev`, which holds a base file of about
16 GiB while it runs; the vocabulary is not read, so 16 GiB covers models up to about 299k tokens). `--draft-file NAME` names the file
`draft-mtp` (a model whose head is a separate file, as Flash-Next's) or `draft-simple` loads with `-md`, in the Hub cache snapshot of
`--repository` at `--revision` (or of `--draft-repository` at `--draft-revision`); `--alternative FILE[,FILE...]` names a quantised file
set of the same repository and revision. The soft limit (2,280 s) stops new candidates; a hard limit of 2,340 s stops every step, both a fixed margin under the job's 40-minute ceiling (D19), and a tune that
is stopped or that measured nothing but the reference leaves its measurements in `record.json` and adopts nothing. The teacher-forced
text is llama.cpp's own `docs/*.md` (MIT), shipped as `localmodels/data/kl-text.txt`. The quality
command gets the live server in `LLAMA_TUNE_SERVER_URL` and the file in `LLAMA_TUNE_MODEL_FILE`, and ends by printing
`{"score": 0.93, "passed": true}`; it exits 0 when it passes. The module is imported on demand.

A lookup that is given a `recipe=TuneRecipe(...)` and finds a tune due (a first use, or a stale record) queues one slurm
job per model and change by running slurm's `submit.py` (`$LOCALMODELS_SUBMIT`, default
`~/dev/turing/preflight/slurm/submit.py`), at most two at a time, under 40 minutes each (D19); the recipe's `command` is the project's own installed
command (for example `<repo>/.venv/bin/<tool> tune`), never `uv run`, which syncs the environment first and can remove
packages installed outside the lock (it removed a CUDA PyTorch build in one project); the answer's `tune` and
`tune_detail` say what happened (`queued`, `already-queued`, `waiting`, `failed-before`, `measured-not-adopted`, ...). Until the
job adopts a record the model runs on its current settings. `retune=RetunePolicy.OFF` (per call) or `LOCALMODELS_RETUNE=off`
(per process; any value but `on` counts as off) turns it off. Under pytest it is off by default (`tune: disabled`, nothing created), so a test suite that loads
models never submits a job; `LOCALMODELS_RETUNE=on` turns it on for a test of the re-tune itself, and `off` still wins over `on`.
Only PyTorch tunes are queued so far.

## Monthly digest

`localmodels digest run [--out DIR] [--source D12]` checks the 13 sources that can change a serving or training rule (llama.cpp
commits and discussions, PyTorch and its libraries, vLLM/SGLang/TRT-LLM, NVIDIA's Spark pages, the NVIDIA forum,
playbooks, Spark Arena, new models, and this host's driver, kernel and DGX OS) with fixed local checks and no
language model. It writes `DIR/<date>.md` (default `DIR` is `~/cache/localmodels/digests`), the raw findings in
`DIR/.raw/<date>.json`, and `DIR/.state.json` (what the next run compares with). A finding line reads
`- [K1,K2] D1 llama.cpp: <finding> (<link>)`, tagged with the workload kinds the source touches. A source whose
check fails is listed under "Failed sources" and never stops the run; the exit code is 1 only if every network source failed. A fourteenth, local source (D14) adds the newest `localmodels refresh` run; a fifteenth (D15) reports a new llama-cpp-python release on PyPI; a sixteenth (D16) compares the large files of every model in the Hugging Face cache with the Hub's main branch and reports those replaced or removed there (a re-quantised upload under the same name, which D12's new-model check never sees).
`deploy/localmodels-digest.timer` runs it on the 1st of each month at 07:00 (install steps in the `.service` file).

`deploy/localmodels-models.timer` looks for new models alone every Monday at 07:30 (`digest run --source D12`). A run of
chosen sources keeps its own last-run time and files (`DIR/<date>-D12.md`, `DIR/.raw/<date>-D12.json`,
`DIR/.state-D12.json`), so it takes nothing away from the monthly note. In a raw file, `sources.D12.findings` lists each
model (`text`, `link`), and `sources.D12.failed` is null, or says why the check could not look; the next run then looks
back to the same time.

## Monthly llama.cpp refresh

`localmodels refresh run [--dry-run] [--retry] [--force-measure] [--candidate TAG] [--urgent]` takes seconds, runs nothing on the GPU and only
submits slurm jobs: a CPU job that builds the newest llama.cpp release when `current` is not it and it was never
compared, and a GPU job that compares that build with `current`, switches to it only when the comparison passes
(speed no slower than the larger of 2 % and the baseline's own spread, K3's KL limits, nothing unmeasured), and
re-measures rules K1-K3 on whichever build is `current` at its end. The records land in
`$LOCALMODELS_STATE_DIR/rules/<K>.json`, so `localmodels rules check` exits 0 once every changed stamp has a holding
record or a stated reason (K5, K6, K8 and K9 are not re-measured here); `rules.md` itself is never rewritten by a job.
Builds that are not `current`, the previous `current` or named in `users.toml` are removed on each run. The previous
`current` stays for a rollback: `localmodels llama switch <previous>`.
A candidate already built (for example by `localmodels llama build --commit <tag>` ahead of the run) is measured
without a build job. `--candidate TAG` compares that release instead of the newest; `--urgent` sends the measure
job through slurm's `urgent.py`, which pauses what can be paused in its way, and needs the candidate built first.

`localmodels refresh status` prints the newest run, kept in `~/cache/localmodels/refresh/<run>/`
(`$LOCALMODELS_REFRESH_DIR` overrides it). `deploy/localmodels-refresh.timer` runs `refresh run` on the 1st of each
month at 09:00, two hours after the digest (install steps in the `.service` file).

## Development

To make a commit refuse private-looking lines (private network addresses, tailnet host names, secret-shaped
strings, and any of your own names listed one regular expression per line in `.private-patterns`, which git
ignores), install the hook once:

```
printf '#!/bin/sh\nexec python3 tools/check_private.py --staged\n' > .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
```


```
uv sync
uv run pytest -q
uv run ruff check .
uv run mypy src
```
