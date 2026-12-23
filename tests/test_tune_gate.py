"""`localmodels settings require`: a long or production job needs a measured record, or a written reason."""

from __future__ import annotations

import json
import os
import sys
import types
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest

from localmodels import cli, retune, settings, tune_gate
from localmodels.enums import DeviceTier, DeviceType, Precision, WorkloadKind
from localmodels.hardware import HardwareReport
from localmodels.pinned import PinnedFile
from localmodels.serving import LoaderDeclaration
from localmodels.serving.server import library_versions
from localmodels.serving.tune import Agreement, hardware_key
from localmodels.settings import ModelIdentity, SettingsRecord, adopt
from localmodels.stack import Engine, Settings, SettingsStatus, TuneState, fingerprint
from tests.test_retune import GPU, Slurm, slurm  # noqa: F401 - the fake slurm fixture, re-used

if TYPE_CHECKING:
    from pathlib import Path

MESMER = ModelIdentity(repository="example/mesmer-4b", revision="c" * 40)  # another project's case, renamed
CPU = HardwareReport(
    platform="linux", arch="aarch64", device=DeviceType.CPU, device_name="CPU", total_memory_gb=122.0,
    tier=DeviceTier.SLOW_CPU,
)  # fmt: skip
HIDING = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")  # what submit.py empties for a --check
DECLARATION = LoaderDeclaration(
    dtypes=(Precision.BFLOAT16,),
    options={"int8_weights": (False, True)},
    reference=Settings(dtype=Precision.BFLOAT16, options={"int8_weights": False}),
)


@pytest.fixture(autouse=True)
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A GB10 that sees its GPU, an empty store, no driver file to find, and a project's loader module."""
    monkeypatch.setenv(settings.STATE_DIR_ENV, str(tmp_path / "state"))
    monkeypatch.setattr(settings, "inspect_hardware", lambda: GPU)
    monkeypatch.setattr(tune_gate, "inspect_hardware", lambda: GPU)
    monkeypatch.setattr(tune_gate, "DRIVER_FILES", (tmp_path / "no-driver",))
    monkeypatch.setattr(settings, "_announced", set())
    module = types.ModuleType("fake_gate_project")
    module.model = lambda _entry: types.SimpleNamespace(declare=lambda: DECLARATION)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_gate_project", module)


def _require(*extra: str, model: ModelIdentity = MESMER, hours: str = "24") -> int:
    flags = ["--model", model.repository, "--revision", model.revision, "--kind", "K6", "--engine", "pytorch"]
    return cli.main(["settings", "require", *flags, "--hours", hours, *extra])


def _log() -> list[dict[str, Any]]:
    path = settings.settings_dir() / tune_gate.GATE_LOG
    return [json.loads(line) for line in path.read_text().splitlines()]


def _store(model: ModelIdentity, **change: Any) -> None:
    record = SettingsRecord(
        model=model, kind=WorkloadKind.K6, hardware=hardware_key(GPU), measured_at=datetime.now(UTC),
        chosen=Settings(dtype=Precision.BFLOAT16, options={"int8_weights": False}), candidate="bfloat16",
        quality="score_agreement(scores)", agreement=Agreement(score=1.0, passed=True, detail="reference"),
        stack=fingerprint(), engine=Engine.PYTORCH, libraries=library_versions(),
    )  # fmt: skip
    adopt(record.model_copy(update=change))


def test_a_long_job_on_an_unmeasured_model_is_refused_with_the_tune_to_run_and_logged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _require() == 1  # a research project's 24 GPU-hours on a setting never measured here
    err = capsys.readouterr().err
    assert "REFUSED example/mesmer-4b (K6, pytorch, 24 h): no measured record" in err
    assert "localmodels settings tune --project <project> --loader <module:function> --entry <entry> " in err
    assert f"--model example/mesmer-4b --revision {'c' * 40} --kind K6 --texts <texts.jsonl>" in err
    assert "(automatic tune: no-recipe)" in err
    (line,) = _log()
    assert (line["allowed"], line["hours"], line["max_untuned_hours"], line["status"]) == (
        False,
        24,
        1.0,
        "rule-other-model",  # K6's rule, measured on other models: not a record of this one
    )
    assert line["stamp"]["status"] == "rule-other-model"
    gguf = ModelIdentity(repository="example/m-gguf", files=(PinnedFile(path="m.gguf", sha256="0" * 64),))
    refused = tune_gate.require(gguf, WorkloadKind.K1, engine=Engine.LLAMA_CPP, hours=24)
    assert "--revision <revision> --file m.gguf --kind K1" in refused.remedy  # named without its commit
    assert _require(hours="0.5") == 0  # a short job needs no record, and is told what a longer one needs
    told = capsys.readouterr().err
    assert "ALLOWED" in told
    assert "a longer run, or production use, needs a measured record or a written reason" in told
    assert _log()[-1]["allowed"] is True


def test_production_needs_a_record_however_short_and_a_written_reason_stands_in_for_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _require("--production", hours="0.1") == 1
    assert "or, if it cannot be measured first, say why with --reason '<why>'" in capsys.readouterr().err
    assert _require("--reason", "  ") == 1  # a blank reason, as from an unset shell variable, is none
    assert _require("--reason", "  ", hours="0.5") == 0  # and does not stop a quick test
    assert _require("--production", "--reason", "the engine is measured next week", hours="0.1") == 0
    line = _log()[-1]
    assert (line["allowed"], line["production"], line["status"], line["written_reason"]) == (
        True,
        True,
        "rule-other-model",  # still logged as unmeasured
        "the engine is measured next week",
    )
    _store(MESMER)
    assert _require("--production", "--reason", "not needed") == 0
    assert _log()[-1]["written_reason"] == ""  # the record allowed it, not the reason


@pytest.mark.parametrize(
    ("flags", "hours", "why"),
    [
        pytest.param(
            ["--max-untuned-hours", "100"], "48", "no measured record", id="the limit is not raised"
        ),
        pytest.param(["--max-untuned-hours", "0.1"], "0.5", "no measured record", id="the limit is lowered"),
        pytest.param([], "-5", "above 0 h", id="negative hours"),
        pytest.param([], "nan", "above 0 h", id="hours that are no number"),
        pytest.param(["--reason", "x"], "0", "above 0 h", id="a reason does not make up for a wrong call"),
    ],
)
def test_no_figure_of_the_call_makes_a_long_job_a_quick_test(flags: list[str], hours: str, why: str) -> None:
    assert _require(*flags, hours=hours) == 1
    assert why in _log()[-1]["reason"]


def test_a_model_named_without_its_revision_may_be_tried_and_is_refused_for_more_in_the_log() -> None:
    flags = ["settings", "require", "--model", "example/m", "--kind", "K6", "--engine", "pytorch"]
    assert cli.main([*flags, "--hours", "0.1"]) == 0
    assert cli.main([*flags, "--hours", "4", "--reason", "x"]) == 1
    assert "cannot identify the model" in _log()[-1]["reason"]
    assert _log()[-1]["remedy"] == "give --revision or --file"


def test_work_no_tune_here_covers_is_told_how_to_file_a_measurement_and_a_filed_one_allows_it() -> None:
    pictures = ModelIdentity(repository="example/pictures", revision="a" * 40)
    for engine in (
        Engine.SGLANG,
        Engine.PYTORCH,
    ):  # the in-process tune compares scores of texts, not pictures
        refused = tune_gate.require(pictures, WorkloadKind.K11, engine=engine, hours=4)
        assert not refused.allowed
        assert f"no tune here measures K11 on {engine.value}: measure it on this machine" in refused.remedy
        assert "localmodels.settings.adopt" in refused.remedy
        assert "settings tune" not in refused.remedy
    _store(pictures, kind=WorkloadKind.K11, engine=Engine.SGLANG)
    assert tune_gate.require(pictures, WorkloadKind.K11, engine=Engine.SGLANG, hours=4).allowed
    gguf = ModelIdentity(repository="example/m-gguf", files=(PinnedFile(path="m.gguf", sha256="0" * 64),))
    in_process = {"engine": Engine.LLAMA_CPP_PYTHON, "hours": 4.0}
    for unlike in (Engine.LLAMA_CPP, None):  # llama-server's record, and one that names no engine
        _store(gguf, kind=WorkloadKind.K1, engine=unlike)
        assert not tune_gate.require(gguf, WorkloadKind.K1, **in_process).allowed
    _store(gguf, kind=WorkloadKind.K1, engine=Engine.LLAMA_CPP_PYTHON)
    assert tune_gate.require(gguf, WorkloadKind.K1, **in_process).allowed


def test_a_measured_record_allows_the_job_and_a_stale_one_still_does_with_its_staleness_logged() -> None:
    _store(MESMER)
    assert _require() == 0
    allowed = _log()[-1]
    assert (allowed["allowed"], allowed["status"], allowed["stale"]) == (True, "tuned", [])
    assert allowed["record_id"] is not None
    assert allowed["stamp"]["record_id"] == allowed["record_id"]
    host_stack = fingerprint()
    old = {**host_stack, "driver": "1.0.0"}  # a stamped part of the stack changed since the tune
    _store(MESMER, stack=old)
    assert _require() == 0  # D2: a stale record stays in use until its confirm tune lands
    stale = _log()[-1]
    assert stale["status"] == "stale"
    assert stale["stale"]


def test_a_rule_or_another_identity_is_not_a_measured_record(capsys: pytest.CaptureFixture[str]) -> None:
    ruled = ModelIdentity(
        repository="mlinslab/neurovfm-dx-ct", revision="d" * 40
    )  # K6's rule names this model
    assert _require(model=ruled) == 1
    assert "only rule K6.precision applies, measured on this model" in capsys.readouterr().err
    assert _log()[-1]["status"] == SettingsStatus.RULE.value
    _store(MESMER)
    other = MESMER.model_copy(update={"revision": "e" * 40})
    assert _require(model=other) == 1
    assert f"records exist under another identity ({'c' * 40})" in capsys.readouterr().err
    by_file = MESMER.model_copy(update={"files": (PinnedFile(path="m.safetensors", sha256="0" * 64),)})
    _store(by_file)  # a project's own tune files its PyTorch model by its files
    assert tune_gate.require(by_file, WorkloadKind.K6, engine=Engine.PYTORCH, hours=24).allowed


def test_a_call_that_can_never_find_a_record_is_refused_naming_what_to_fix(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    llama = tune_gate.require(
        MESMER, WorkloadKind.K1, engine=Engine.LLAMA_CPP, hours=24, written_reason="misnamed all the same"
    )
    assert (llama.allowed, "give --file for each part" in llama.reason) == (False, True)
    assert len(_log()) == 1  # every decision is logged

    def broken(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("store unreadable")

    monkeypatch.setattr(settings, "lookup", broken)
    failed = tune_gate.require(MESMER, WorkloadKind.K6, engine=Engine.PYTORCH, hours=24)  # never raises
    assert (failed.allowed, failed.reason) == (False, "the check failed: RuntimeError: store unreadable")
    assert _log()[-1]["reason"] == failed.reason
    capsys.readouterr()
    log = settings.settings_dir() / tune_gate.GATE_LOG
    log.unlink()
    log.mkdir()  # a log that cannot be written
    assert not tune_gate.require(MESMER, WorkloadKind.K6, engine=Engine.PYTORCH, hours=24).allowed
    err = capsys.readouterr().err
    assert "REFUSED example/mesmer-4b" in err
    assert f"the decision is not in {log}" in err


def test_a_hidden_gpu_is_named_instead_of_looking_up_a_cpu_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    driver = tmp_path / "version"
    driver.write_text("NVRM version")
    monkeypatch.setattr(tune_gate, "inspect_hardware", lambda: CPU)  # what a CPU-only slurm job sees
    monkeypatch.setattr(tune_gate, "DRIVER_FILES", (driver,))
    assert _require() == 1
    err = capsys.readouterr().err
    assert f"this process sees no GPU though the host has one ({driver})" in err
    assert "the submitting shell, not a CPU-only job" in err
    monkeypatch.setattr(tune_gate, "DRIVER_FILES", (tmp_path / "absent",))  # a host without a GPU
    monkeypatch.setattr(settings, "inspect_hardware", lambda: CPU)
    _store(MESMER, hardware=hardware_key(CPU))  # a CPU measurement is no record of the job's GPU
    assert _require() == 1
    err = capsys.readouterr().err
    assert "this host has no GPU, so no record of the job's GPU can be found here" in err
    assert "the machine whose GPU the job will use" in err


def test_a_submission_check_which_hides_the_gpu_still_finds_the_record_and_queues_no_tune(
    slurm: Slurm,  # noqa: F811 - the fixture imported above
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def visible() -> HardwareReport:
        return CPU if "" in (os.environ.get(name) for name in HIDING) else GPU

    monkeypatch.setattr(tune_gate, "inspect_hardware", visible)
    monkeypatch.setattr(settings, "inspect_hardware", visible)
    driver = tmp_path / "version"
    driver.write_text("NVRM version")
    monkeypatch.setattr(tune_gate, "DRIVER_FILES", (driver,))
    for name in HIDING:  # as submit.py runs a --check
        monkeypatch.setenv(name, "")
    monkeypatch.setenv(retune.SUBMISSION_CHECK_ENV, "1")
    texts = str(tmp_path / "texts.jsonl")
    loader = ["--project", "p", "--loader", "fake_gate_project:model", "--entry", "m", "--texts", texts]
    assert _require(*loader) == 1
    assert "(automatic tune: disabled, inside a submission check)" in capsys.readouterr().err
    assert (
        slurm.submissions() == []
    )  # submit.py refuses one from a check, and that would count as a failed tune
    monkeypatch.delenv(retune.SUBMISSION_CHECK_ENV)
    assert _require(*loader) == 1  # outside a check it is queued: the check left no failure behind
    slurm.live("101")
    monkeypatch.setenv(retune.SUBMISSION_CHECK_ENV, "1")
    capsys.readouterr()
    assert _require(*loader) == 1
    assert "wait for the tune, slurm job 101, to end" in capsys.readouterr().err  # not run by hand beside it
    _store(MESMER)
    assert _require() == 0
    assert _log()[-1]["status"] == "tuned"
    assert [os.environ[name] for name in HIDING] == ["", ""]  # hidden again for what the check runs next


def test_with_the_loader_given_the_check_queues_the_tune_and_names_its_job(
    slurm: Slurm,  # noqa: F811 - the fixture imported above
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(tune_gate, "inspect_hardware", lambda: GPU)
    texts = tmp_path / "texts.jsonl"
    loader = [
        "--project",
        "proj",
        "--loader",
        "fake_gate_project:model",
        "--entry",
        "mesmer-4b",
        "--texts",
        str(texts),
    ]
    assert _require(*loader) == 1
    assert "wait for the tune, slurm job 101, to end; then submit again" in capsys.readouterr().err
    (submitted,) = slurm.submissions()
    command = submitted[submitted.index("--") + 1 :]
    assert (
        command[command.index("settings") + 1] == "tune"
    )  # the project's in-process tune, as the recipe has it
    line = _log()[-1]
    assert (line["tune"], line["tune_detail"]) == (TuneState.QUEUED.value, "101")
    assert _require(*loader[:4]) == 1  # some of the loader's flags but not all
    assert "give --project, --loader, --entry and --texts together" in capsys.readouterr().err
    assert _require(*loader, "--kind", "K11") == 1  # the last --kind counts: a picture model
    assert "no tune here measures K11 on pytorch" in capsys.readouterr().err
    assert len(slurm.submissions()) == 1  # no text tune is queued for it
    real_lookup = settings.lookup

    def being_queued(*args: Any, **kwargs: Any) -> settings.SettingsAnswer:
        answer = real_lookup(*args, **kwargs)  # as when another process is submitting the tune right now
        return answer.model_copy(update={"tune": TuneState.ALREADY_QUEUED, "tune_detail": None})

    monkeypatch.setattr(settings, "lookup", being_queued)
    assert _require(*loader) == 1
    err = capsys.readouterr().err
    assert "run the check again in a minute for its slurm job id" in err
    assert "localmodels settings tune" not in err  # a second tune by hand would duplicate it
    broken = [*loader[:3], "fake_gate_project:missing", *loader[4:]]
    assert _require(*broken) == 1
    assert "the loader fake_gate_project:missing gave no declaration for mesmer-4b" in _log()[-1]["reason"]
    assert _require(*broken, hours="0.5") == 0  # a short job does not build the tune
