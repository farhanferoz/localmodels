"""`localmodels settings require`: a long or production GPU job needs measured settings, or a written reason.

A project calls it before submitting a GPU job, best as the job's ``submit.py --check`` (design
docs/research/in-process-tune-design-2026-11-20.md, section 2.7; D33). A quick or throwaway test, expected to
run no longer than ``--max-untuned-hours``, goes ahead and is told what a longer run needs. A longer job, or
one marked ``--production`` however short, is allowed when ``settings.lookup`` answers from a record of this
machine: tuned, or stale, which D2 keeps in use until its confirm tune lands. Without one it needs
``--reason``, which is kept in the log. The refusal names the tune to run, the tune job ``lookup`` queued when
the caller gave the loader's flags, or, for work no tune here covers, how to record a measurement. Every
decision, allows included, is one line on stderr and one JSON line in ``<state>/settings/gate.jsonl``.
"""

from __future__ import annotations

import json
import shlex
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from localmodels.enums import DeviceType, WorkloadKind
from localmodels.hardware import ignoring_visibility, inspect_hardware
from localmodels.stack import (
    AMDGPU_VERSION_FILE,
    DEFAULT_MAX_UNTUNED_HOURS,
    MEASURED_STATUSES,
    NVIDIA_VERSION_FILE,
    TUNED_KINDS,
    Engine,
    SettingsStatus,
    StoreState,
    TuneState,
)

if TYPE_CHECKING:
    import argparse
    from collections.abc import Iterator

    from localmodels.hardware import HardwareReport
    from localmodels.settings import ModelIdentity, SettingsAnswer, TuneRecipe

GATE_LOG: Final = "gate.jsonl"  # in the settings store, beside the records
#: Said with every refusal for want of a record (D33): the owner's other way through the process.
OR_REASON: Final = (
    "or, if it cannot be measured first, say why with --reason '<why>', which is kept in the log"
)
#: files that exist only on a host with a GPU driver loaded (``stack``'s driver readings)
DRIVER_FILES: Final = (NVIDIA_VERSION_FILE, AMDGPU_VERSION_FILE)
_JOB_QUEUED: Final = frozenset({TuneState.QUEUED, TuneState.ALREADY_QUEUED})


class GateDecision(BaseModel):
    """Whether a job may be submitted, why, and what to do when it may not."""

    model_config = ConfigDict(frozen=True)

    allowed: bool
    reason: str
    remedy: str = ""
    hardware: str = ""
    status: SettingsStatus | None = None
    record_id: str | None = None
    stale: list[str] = Field(default_factory=list)
    tune: TuneState | None = None
    tune_detail: str | None = None
    written_reason: str = ""  # the caller's, when it is what allowed the job


class _Asked(NamedTuple):
    """The job the check was asked about."""

    model: ModelIdentity
    kind: WorkloadKind
    engine: Engine
    hours: float
    max_untuned_hours: float
    production: bool
    written_reason: str

    @property
    def quick(self) -> bool:
        """Whether it is a quick or throwaway test, which needs no record."""
        return not self.production and 0 < self.hours <= self.quick_hours

    @property
    def quick_hours(self) -> float:
        """The longest quick test: the caller may ask for less than the default, never more."""
        return min(self.max_untuned_hours, DEFAULT_MAX_UNTUNED_HOURS)


def _tune_command(model: ModelIdentity, kind: WorkloadKind, engine: Engine, recipe: TuneRecipe | None) -> str:
    """The command that measures ``model`` here: the recipe's, else the tune's with placeholders to fill.

    "" when no tune in this package measures that kind on that engine.
    """
    if recipe is not None:
        return shlex.join(recipe.command)
    if kind not in TUNED_KINDS.get(engine, ()):
        return ""
    revision = model.revision or "<revision>"  # a file-set identity may be named without its commit
    if engine is Engine.LLAMA_CPP:
        files = " ".join(f"--file {shlex.quote(f.path)}" for f in model.files)
        return (
            f"python -m localmodels.llama_tune --repository {model.repository} --revision {revision} "
            f"{files} --kind {kind.value} --role <role> --prompts <prompts.jsonl> --prompt-tokens <n> "
            "--run-dir <dir>"
        )
    return (
        f"localmodels settings tune --project <project> --loader <module:function> --entry <entry> "
        f"--model {model.repository} --revision {revision} --kind {kind.value} --texts <texts.jsonl>"
    )


def _call_problem(asked: _Asked) -> str:
    """What is wrong with the call itself; "" for nothing. No written reason makes up for it.

    A PyTorch record is under the snapshot (the in-process tune's) or under files (a project's own tune), so
    neither is a misnamed call; ``_why_refused`` names the other identity when it holds the record.
    """
    if not asked.hours > 0:  # NaN included
        return f"a job's expected run time is above 0 h, not {asked.hours:g}"
    if asked.engine is Engine.LLAMA_CPP and not asked.model.files:
        return "a llama.cpp model's records are filed by its files: give --file for each part"
    return ""


@contextmanager
def _job_gpu() -> Iterator[HardwareReport]:
    """The GPU the job will get, for the block and every probe in it.

    ``submit.py`` runs a job's ``--check`` with the GPU hidden by the visibility variables, and the job itself
    gets the GPU; so the variables are ignored when they leave this process none.
    """
    report = inspect_hardware()
    if report.device is DeviceType.CPU:
        with ignoring_visibility():
            yield inspect_hardware()
    else:
        yield report


class _NoGpu(NamedTuple):
    reason: str
    remedy: str


def _no_gpu(report: HardwareReport) -> _NoGpu | None:
    """Why this process can find no record of the job's GPU, and the remedy; None when it sees a GPU.

    A GPU withheld from this process (by a CPU-only slurm job's device cgroup) and a host without one are told
    apart by a driver's file, which neither the device cgroup nor ``CUDA_VISIBLE_DEVICES`` hides.
    """
    if report.device is not DeviceType.CPU:
        return None
    if driver := next((str(path) for path in DRIVER_FILES if path.exists()), ""):
        return _NoGpu(
            f"this process sees no GPU though the host has one ({driver}), so no GPU record can be found",
            "run the check where the job's GPU is visible: the submitting shell, not a CPU-only job",
        )
    return _NoGpu(
        "this host has no GPU, so no record of the job's GPU can be found here",
        "run the check on the machine whose GPU the job will use",
    )


def _why_refused(answer: SettingsAnswer, hardware: str) -> str:
    """Why no measured record answers ``answer``'s model: its status, the store's state, other identities."""
    from localmodels.settings import stored_identities  # noqa: PLC0415 - the lookup's module, loaded by the check

    name = f"{answer.model.repository} ({answer.kind.value}, {answer.engine.value})"
    parts = [f"no measured record for {name} on this machine ({hardware})"]
    if answer.rule is not None:
        measured = "this model" if answer.rule.applied else ", ".join(answer.rule.models) or "no named model"
        parts.append(
            f"only rule {answer.rule.id} applies, measured on {measured}, not on this file and machine"
        )
    if answer.store is not StoreState.OK:
        parts.append(f"the settings store is {answer.store.value}")
    others = [
        other.revision or ", ".join(f.path for f in other.files) or other.unpinned
        for _, other in stored_identities(answer.model.repository, answer.kind)
        if other.key != answer.model.key
    ]
    if others:
        parts.append(
            f"records exist under another identity ({'; '.join(others)}): name the model as its tune did"
        )
    return "; ".join(parts)


def _remedy(answer: SettingsAnswer, command: str) -> str:
    """What to do about a refusal, by what ``lookup`` did about the tune."""
    detail = answer.tune_detail or ""
    if answer.tune in _JOB_QUEUED:
        if detail:
            return f"wait for the tune, slurm job {detail}, to end; then submit again"
        # retune.py: another process is submitting the tune right now; a second one by hand would duplicate it
        return "another process is queuing the tune now: run the check again in a minute for its slurm job id"
    if not command:
        return (
            f"no tune here measures {answer.kind.value} on {answer.engine.value}: measure it on this machine "
            "through slurm (time, peak memory, and its output against a reference) and file the result with "
            f"localmodels.settings.adopt; {OR_REASON}"
        )
    why = f" (automatic tune: {answer.tune.value}{f', {detail}' if detail else ''})"
    return f"run the tune on this machine, through slurm with --gpu: {command}{why}; {OR_REASON}"


def _decide(asked: _Asked, recipe: TuneRecipe | None) -> tuple[GateDecision, SettingsAnswer | None]:
    """The decision, and the lookup answer it was made from (None when no lookup was needed)."""
    if asked.quick:
        reason = (
            f"expected {asked.hours:g} h, at most {asked.quick_hours:g} h: go ahead as a quick or "
            "throwaway test; a longer run, or production use, needs a measured record or a written reason"
        )
        return GateDecision(allowed=True, reason=reason), None
    if problem := _call_problem(asked):
        return GateDecision(allowed=False, reason=problem, remedy="fix the call"), None
    decision, answer = _by_record(asked, recipe)
    if decision.allowed or not asked.written_reason:
        return decision, answer
    accepted = {
        "allowed": True,
        "reason": f"{decision.reason}; written reason: {asked.written_reason}",
        "remedy": "",
        "written_reason": asked.written_reason,
    }
    return decision.model_copy(update=accepted), answer


def _by_record(asked: _Asked, recipe: TuneRecipe | None) -> tuple[GateDecision, SettingsAnswer | None]:
    """The decision by the settings store alone, whatever reason the caller wrote."""
    from localmodels import settings  # noqa: PLC0415 - the lookup's module, loaded by the check
    from localmodels.serving.server import library_versions  # noqa: PLC0415
    from localmodels.serving.tune import hardware_key  # noqa: PLC0415

    model, kind, engine = asked.model, asked.kind, asked.engine
    with _job_gpu() as report:
        hardware = hardware_key(report)
        if no_gpu := _no_gpu(report):
            refused = GateDecision(
                allowed=False, reason=no_gpu.reason, remedy=no_gpu.remedy, hardware=hardware
            )
            return refused, None
        answer = settings.lookup(model, kind, engine=engine, libraries=library_versions(), recipe=recipe)
    record_id = f"{answer.record.path}@{answer.record.measured_at.isoformat()}" if answer.record else None
    common: dict[str, Any] = {
        "hardware": hardware,
        "status": answer.status,
        "record_id": record_id,
        "stale": answer.stale,
        "tune": answer.tune,
        "tune_detail": answer.tune_detail,
    }
    if answer.status in MEASURED_STATUSES:
        stale = (
            f"; stale ({'; '.join(answer.stale)}), its confirm tune: {answer.tune.value}"
            if answer.stale
            else ""
        )
        reason = f"measured record {answer.record.candidate if answer.record else ''} on this machine{stale}"
        return GateDecision(allowed=True, reason=reason, **common), answer
    remedy = _remedy(answer, _tune_command(model, kind, engine, recipe))
    return GateDecision(allowed=False, reason=_why_refused(answer, hardware), remedy=remedy, **common), answer


def _log(decision: GateDecision, asked: dict[str, Any], answer: SettingsAnswer | None) -> None:
    """One line on stderr and one JSON line in the gate's log, for every decision."""
    from localmodels.settings import settings_dir  # noqa: PLC0415 - the lookup's module, loaded by the check

    verdict = "ALLOWED" if decision.allowed else "REFUSED"
    tail = f"; {decision.remedy}" if decision.remedy else ""
    sys.stderr.write(
        f"settings require: {verdict} {asked['model']} ({asked['kind']}, {asked['engine']}, "
        f"{asked['hours']:g} h): {decision.reason}{tail}\n"
    )
    line = {
        "time": datetime.now(UTC).isoformat(),
        **asked,
        **decision.model_dump(mode="json"),
        "stamp": answer.stamp().model_dump(mode="json") if answer is not None else None,
    }
    path = settings_dir() / GATE_LOG
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
    except OSError as exc:  # the stderr line above still records the decision
        sys.stderr.write(f"settings require: the decision is not in {path}: {exc}; fix the settings store\n")


def _logged(decision: GateDecision, answer: SettingsAnswer | None, asked: _Asked) -> GateDecision:
    """``decision``, after logging it with what was asked."""
    line = {
        "model": asked.model.repository,
        "model_key": asked.model.key,
        "kind": asked.kind.value,
        "engine": asked.engine.value,
        "hours": asked.hours,
        "max_untuned_hours": asked.max_untuned_hours,
        "production": asked.production,
    }
    _log(decision, line, answer)
    return decision


def require(
    model: ModelIdentity,
    kind: WorkloadKind,
    *,
    engine: Engine,
    hours: float,
    max_untuned_hours: float = DEFAULT_MAX_UNTUNED_HOURS,
    production: bool = False,
    written_reason: str = "",
    recipe: TuneRecipe | None = None,
) -> GateDecision:
    """Whether a GPU job expected to run ``hours`` may load ``model`` for ``kind`` work here; it never raises.

    A quick test (``max_untuned_hours`` at most) always may. A longer job, or any ``production`` one, needs a
    measured record or a ``written_reason`` (D33). ``recipe`` (the project's tune,
    ``inprocess_tune.in_process_recipe``) lets ``lookup`` queue a tune that is due (D2) and is the command a
    refusal names. The decision is logged, allows included; a check that fails is a logged refusal naming the
    error, so a project's submit script gets a decision, not a traceback.
    """
    return _require(
        _Asked(model, kind, engine, hours, max_untuned_hours, production, written_reason.strip()), recipe
    )


def _require(asked: _Asked, recipe: TuneRecipe | None) -> GateDecision:
    """``require`` for a job already described."""
    try:
        decision, answer = _decide(asked, recipe)
    except Exception as exc:  # noqa: BLE001 - a guard decides; an error it cannot settle refuses the job
        reason = f"the check failed: {type(exc).__name__}: {exc}"
        decision = GateDecision(allowed=False, reason=reason, remedy="fix the error, then check again")
        answer = None
    return _logged(decision, answer, asked)


def cmd_settings_require(args: argparse.Namespace) -> int:
    """`localmodels settings require`: exit 0 when the job may be submitted, 1 when it is refused."""
    from localmodels import settings  # noqa: PLC0415 - the lookup's module, loaded by the check

    kind, engine = WorkloadKind(args.kind), Engine(args.engine)
    unidentified = ""
    try:
        model = settings.identity_of(args.model, args.revision, args.file)
    except ValueError as exc:  # a quick test needs no identity; anything else is refused below
        model = settings.ModelIdentity(repository=args.model, unpinned="not identified")
        unidentified = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
    asked = _Asked(
        model,
        kind,
        engine,
        args.hours,
        args.max_untuned_hours,
        args.production,
        (args.reason or "").strip(),
    )
    recipe = None
    if not asked.quick:
        if unidentified:
            remedy = "give --revision or --file"
            if args.file:
                remedy = "each --file must be in the Hugging Face cache at --revision, where its hash is read"
            return _refuse_call(asked, f"cannot identify the model: {unidentified}", remedy)
        loader_flags = (args.project, args.loader, args.entry, args.texts)
        if any(loader_flags) and not all(loader_flags):
            remedy = "give --project, --loader, --entry and --texts together, or none"
            return _refuse_call(asked, "only some of the loader's flags are given", remedy)
        if all(loader_flags) and engine is Engine.PYTORCH and kind in TUNED_KINDS[engine]:
            try:
                recipe = _recipe(args, model, kind)
            except Exception as exc:  # noqa: BLE001 - the project's own loader code; any failure is a logged refusal
                failure = f"{type(exc).__name__}: {exc}"
                reason = f"the loader {args.loader} gave no declaration for {args.entry}: {failure}"
                remedy = "fix --loader or --entry: the factory must import and declare the entry"
                return _refuse_call(asked, reason, remedy)
    return 0 if _require(asked, recipe).allowed else 1


def _refuse_call(asked: _Asked, reason: str, remedy: str) -> int:
    """Refuse a call that cannot be looked up as it is, logged like any other decision; the exit code."""
    _logged(GateDecision(allowed=False, reason=reason, remedy=remedy), None, asked)
    return 1


def _recipe(args: argparse.Namespace, model: ModelIdentity, kind: WorkloadKind) -> TuneRecipe:
    """The project's in-process tune as a recipe, its reference named from the loader's own declaration."""
    from localmodels.inprocess_tune import in_process_recipe  # noqa: PLC0415
    from localmodels.serving.loader import resolve_factory  # noqa: PLC0415

    declaration = resolve_factory(args.loader)(args.entry).declare()
    return in_process_recipe(
        project=args.project,
        loader=args.loader,
        entry=args.entry,
        model=model,
        kind=kind,
        texts=Path(args.texts),
        workdir=Path.cwd(),
        reference=declaration.reference_name(),
    )


def register_require(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `settings require` to the `settings` group."""
    p = commands.add_parser(
        "require", help="a long or production GPU job needs measured settings, or a reason"
    )
    p.add_argument("--model", required=True, help="Hugging Face repository id")
    p.add_argument("--revision", default=None, help="the model's 40-character commit")
    p.add_argument(
        "--file", action="append", help="a GGUF file of a llama.cpp model (repeat for split parts)"
    )
    p.add_argument("--kind", required=True, choices=[k.value for k in WorkloadKind])
    p.add_argument("--engine", required=True, choices=[e.value for e in Engine])
    p.add_argument("--hours", type=float, required=True, help="the job's expected run time, in hours")
    p.add_argument(
        "--max-untuned-hours",
        type=float,
        default=DEFAULT_MAX_UNTUNED_HOURS,
        help="a quick or throwaway test, expected to run no longer, needs no measured record; at most 1",
    )
    p.add_argument(
        "--production",
        action="store_true",
        help="the settings go into production: a record or a reason is needed however short the job",
    )
    p.add_argument(
        "--reason", default=None, help="why the job runs without a measured record; kept in the log"
    )
    p.add_argument("--project", default=None, help="with --loader, --entry and --texts: the in-process tune")
    p.add_argument("--loader", default=None, help="MODULE:ATTRIBUTE of the project's loader factory")
    p.add_argument("--entry", default=None, help="the project's name for the model")
    p.add_argument("--texts", default=None, help="the project's tune texts (JSONL)")
    p.set_defaults(fn=cmd_settings_require)
