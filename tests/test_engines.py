"""`localmodels engines ...`: version records, tag choice, switch refusals and prune. No network or Docker."""

from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from localmodels import engine_refresh, retune
from localmodels.atomic import write_text_atomically
from localmodels.cli import main
from localmodels.engines import (
    SOURCES,
    Approval,
    GateVerdict,
    NoRedirect,
    Pin,
    Publisher,
    Response,
    VersionRecord,
    VersionSource,
    keep_list,
    list_tags,
    matching_tags,
    newest_untried,
    pins_for,
    prune,
    read_approvals,
    read_record,
    record_path,
    register_approval,
    register_pin,
    sources_for,
    switch,
    tried_tags,
    versions_dir,
    write_record,
)
from localmodels.stack import Engine

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

DIGEST = "sha256:" + "ab" * 32
CHALLENGE = 'Bearer realm="https://auth.example/token",service="registry.example",scope="repository:a/b:pull"'


def source(engine: Engine, publisher: Publisher = Publisher.OFFICIAL) -> VersionSource:
    return next(s for s in SOURCES if s.engine == engine and s.publisher == publisher)


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LOCALMODELS_STATE_DIR", str(tmp_path))
    return tmp_path


def make(
    engine: Engine,
    tag: str,
    gate: GateVerdict = GateVerdict.PASSED,
    publisher: Publisher = Publisher.OFFICIAL,
    *,
    pulled: bool = True,
) -> VersionRecord:
    record = VersionRecord(
        engine=engine,
        tag=tag,
        image=f"repo/{engine.value}-{tag}@{DIGEST}",
        publisher=publisher,
        gate=gate,
        pulled=pulled,
    )
    write_record(record)
    return record


def test_record_round_trips_and_ignores_unknown_fields(state: Path) -> None:
    record = VersionRecord(
        engine=Engine.SGLANG,
        tag="v0.5.23-cu130",
        image=f"lmsysorg/sglang@{DIGEST}",
        publisher=Publisher.OFFICIAL,
        sparkrun_version="0.3.1",
        recipes={"nvidia/Qwen3-30B-A3B-NVFP4": "name: x\n"},
        results=[{"phase": "16 at once", "tokens_per_s": 1010.5}],
        gate=GateVerdict.RECORD_ONLY,
    )
    path = write_record(record)
    assert path == state / "engines" / "sglang" / "versions" / "v0.5.23-cu130" / "record.json"
    back = read_record(Engine.SGLANG, "v0.5.23-cu130")
    assert back is not None
    assert back.model_dump(exclude={"recorded_at"}) == record.model_dump(exclude={"recorded_at"})
    assert back.recorded_at  # set when written
    stored = json.loads(path.read_text(encoding="utf-8"))
    write_text_atomically(path, json.dumps({**stored, "added_by_a_newer_writer": [1]}))
    assert read_record(Engine.SGLANG, "v0.5.23-cu130") == back
    for bad in ({"image": "repo:latest"}, {"tag": "../x"}):
        write_text_atomically(path, json.dumps({**stored, **bad}))
        assert read_record(Engine.SGLANG, "v0.5.23-cu130") is None  # refused, not half-read
    assert read_record(Engine.SGLANG, "../v0.5.23-cu130") is None


def test_tag_order_forms_and_the_newest_never_tried() -> None:
    trt = source(Engine.TRTLLM)
    tags = ["1.3.0rc13", "1.3.0rc3", "1.4.0rc3", "1.4.0", "1.4.0rc13", "1.4.0-runtime", "latest", "1.4"]
    assert matching_tags(trt, tags) == ["1.3.0rc3", "1.3.0rc13", "1.4.0rc3", "1.4.0rc13", "1.4.0"]
    variants = ["v0.5.23-cu130", "v0.5.23-cu130-runtime", "v0.5.23-cu130-efa", "v0.5.23", "v0.5.9-cu130"]
    sglang = source(Engine.SGLANG)
    hotfixes = ["v0.5.10.post1-cu130", "v0.5.10-cu130", "v0.5.10rc0-cu130", "v0.5.10.post1-cu130-runtime"]
    # an official hotfix release comes after its base; release candidates are not offered
    expected = ["v0.5.9-cu130", "v0.5.10-cu130", "v0.5.10.post1-cu130", "v0.5.23-cu130"]
    assert matching_tags(sglang, [*variants, *hotfixes]) == expected
    official = source(Engine.VLLM)
    community = source(Engine.VLLM, Publisher.COMMUNITY)
    mixed = ["v0.33.0", "v0.33.0-gb10.0", "v0.33.0rc1", "v0.9.0", "v0.32.0-gb10.10", "v0.32.0-gb10.2"]
    assert matching_tags(official, mixed) == ["v0.9.0", "v0.33.0"]
    assert matching_tags(community, mixed) == ["v0.32.0-gb10.2", "v0.32.0-gb10.10", "v0.33.0-gb10.0"]
    assert newest_untried(trt, tags, tried={"1.3.0rc13"}) == "1.4.0"
    assert newest_untried(trt, tags, tried={"1.4.0"}) is None  # the newest failed: wait for a newer tag
    assert newest_untried(trt, ["latest"], tried=set()) is None
    odd = ["1.4.0\n", "1." + "9" * 5000 + ".0", "\u0661.4.0"]  # newline, a huge number, a non-ASCII digit
    assert matching_tags(trt, odd) == []
    assert [s.publisher for s in sources_for(Engine.VLLM)] == [Publisher.OFFICIAL, Publisher.COMMUNITY]
    assert sglang.reference == "lmsysorg/sglang"
    assert community.reference == "ghcr.io/timothystewart6/vllm-gb10"


class FakeRegistry:
    """Docker Hub's shape: a 401 with a bearer challenge, a token endpoint, then pages joined by Link."""

    def __init__(self, pages: Sequence[Sequence[str]], *, other_host: bool = False) -> None:
        self.pages, self.other_host = pages, other_host
        self.calls: list[tuple[str, dict[str, str]]] = []

    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> Response:
        self.calls.append((url, dict(headers)))
        if url.startswith("https://auth.example/token"):
            return Response(200, {}, json.dumps({"token": "t0k"}).encode())
        if headers.get("authorization") != "Bearer t0k":
            return Response(401, {"www-authenticate": CHALLENGE}, b"{}")
        index = 1 if "last=" in url else 0
        link = {}
        if index + 1 < len(self.pages):
            host = "https://elsewhere.example" if self.other_host else ""
            link = {"link": f'<{host}/v2/a/b/tags/list?n=1000&last=x>; rel="next"'}
        return Response(200, link, json.dumps({"tags": list(self.pages[index])}).encode())


def test_tag_listing_follows_the_token_challenge_and_the_next_link() -> None:
    src = VersionSource(Engine.SGLANG, "registry.example", "a/b", SOURCES[2].tag_pattern, Publisher.OFFICIAL)
    fake = FakeRegistry([["latest", "v0.5.1-cu130"], ["v0.5.23-cu130", "v0.5.1-cu130"]])
    listing = list_tags(src, fetch=fake)
    assert listing.reason is None
    assert listing.tags == ("latest", "v0.5.1-cu130", "v0.5.23-cu130")  # page 2 read; duplicates once
    assert newest_untried(src, listing.tags, tried=set()) == "v0.5.23-cu130"
    token_call = next(url for url, _ in fake.calls if url.startswith("https://auth.example"))
    assert "service=registry.example" in token_call
    assert all(headers.get("authorization") == "Bearer t0k" for url, headers in fake.calls[2:])
    # a page that points at another host is not followed (the token stays with the registry)
    leaky = FakeRegistry([["a"], ["b"]], other_host=True)
    listing = list_tags(src, fetch=leaky)
    assert listing.tags == ()
    assert "another host" in (listing.reason or "")
    assert not any(url.startswith("https://elsewhere.example") for url, _ in leaky.calls)


def test_tag_listing_returns_the_reason_instead_of_raising() -> None:
    def down(url: str, headers: Mapping[str, str], timeout: float) -> Response:
        raise TimeoutError("timed out")

    def garbage(url: str, headers: Mapping[str, str], timeout: float) -> Response:
        return Response(200, {}, b"<html>")

    def refused(url: str, headers: Mapping[str, str], timeout: float) -> Response:
        return Response(401, {}, b"")

    def odd_tags(url: str, headers: Mapping[str, str], timeout: float) -> Response:
        return Response(200, {}, json.dumps({"tags": [1, {"a": 1}, "1.4.0"]}).encode())

    assert list_tags(SOURCES[0], fetch=odd_tags).tags == ("1.4.0",)  # non-strings are skipped, never raised
    redirected = urllib.request.Request(
        "https://registry-1.docker.io/v2/x", headers={"Authorization": "Bearer t"}
    )
    with pytest.raises(urllib.error.HTTPError):  # a redirect is refused: the token never follows it elsewhere
        NoRedirect().redirect_request(redirected, None, 307, "moved", {}, "https://elsewhere.example/x")

    for fetch, words in ((down, "timed out"), (garbage, "JSONDecodeError"), (refused, "no usable token")):
        listing = list_tags(SOURCES[0], fetch=fetch)
        assert listing.tags == ()
        assert words in (listing.reason or "")


def test_switch_refuses_an_unpassed_or_community_version_unless_overridden() -> None:
    folder = versions_dir(Engine.VLLM)
    make(Engine.VLLM, "v0.31.0")
    assert switch(Engine.VLLM, "v0.31.0") is None
    make(Engine.VLLM, "v0.32.0", GateVerdict.FAILED)
    problem = switch(Engine.VLLM, "v0.32.0")
    assert problem is not None
    assert "gate verdict is failed" in problem
    make(Engine.VLLM, "v0.33.0", GateVerdict.NOT_RUN)
    assert switch(Engine.VLLM, "v0.33.0", override="owner: go") is not None  # no gate was run
    assert switch(Engine.VLLM, "v9.9.9", override="owner: go") is not None  # no record
    sibling = VersionRecord(
        engine=Engine.VLLM, tag="evil", publisher=Publisher.OFFICIAL, gate=GateVerdict.PASSED
    )
    write_text_atomically(folder.parent / "evil" / "record.json", sibling.model_dump_json())
    assert switch(Engine.VLLM, "../evil") is not None  # a tag is a plain folder name, not a path
    assert (folder / "current").readlink().name == "v0.31.0"

    assert switch(Engine.VLLM, "v0.32.0", override="owner: 2 (slower but fine)") is None
    assert (folder / "current").readlink().name == "v0.32.0"
    assert (folder / "previous").readlink().name == "v0.31.0"
    kept = json.loads((folder / "v0.32.0" / "override.json").read_text(encoding="utf-8"))
    assert kept["override"] == "owner: 2 (slower but fine)"
    assert "gate verdict is failed" in kept["refused"]
    failed = read_record(Engine.VLLM, "v0.32.0")
    assert failed is not None
    assert failed.gate is GateVerdict.FAILED  # the verdict stays as measured

    make(Engine.VLLM, "v0.33.0-gb10.0", GateVerdict.PASSED, Publisher.COMMUNITY)
    community = switch(Engine.VLLM, "v0.33.0-gb10.0")
    assert community is not None
    assert "community image" in community
    assert switch(Engine.VLLM, "v0.33.0-gb10.0", override="owner: use the machine build") is None
    assert (folder / "current").readlink().name == "v0.33.0-gb10.0"
    assert switch(Engine.PYTORCH, "x") is not None  # not a container engine
    assert switch(Engine.VLLM, "current") is not None  # a link name is not a version
    assert switch(Engine.VLLM, "previous") is not None
    assert (folder / "previous").readlink().name == "v0.32.0"
    imageless = VersionRecord(
        engine=Engine.VLLM, tag="v0.34.0", publisher=Publisher.OFFICIAL, gate=GateVerdict.FAILED
    )
    write_record(imageless)
    assert (
        switch(Engine.VLLM, "v0.34.0", override="owner: go") is not None
    )  # nothing to run: no override helps


def pulled(tag: str) -> bool | None:
    record = read_record(Engine.TRTLLM, tag)
    return None if record is None else record.pulled


def test_prune_removes_only_what_the_keep_list_does_not_name(
    state: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    study = state / "study" / "pin.json"
    write_text_atomically(study, "{}")
    pins = [Pin("1.1.0", study)]
    folder = versions_dir(Engine.TRTLLM)
    for tag in ("1.3.0", "1.4.0rc3", "1.4.0", "1.2.0", "1.1.0", "1.0.0"):
        make(Engine.TRTLLM, tag)
    make(Engine.TRTLLM, "0.9.0", pulled=False)
    assert switch(Engine.TRTLLM, "1.3.0") is None
    assert switch(Engine.TRTLLM, "1.4.0rc3") is None  # 1.3.0 is now previous
    users = '[projects]\nstudy = "1.4.0rc3"\nlong = "1.2.0"\nfollower = "current"\n'
    (folder / "users.toml").write_text(users, encoding="utf-8")
    run: list[Sequence[str]] = []
    moved = "repo/trtllm-1.4.0:1.4.0"  # the tag was pulled again since, for another image

    def docker(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if command[1] == "image":  # ``docker image inspect --format {{.Id}} <reference>``
            image = "sha256:b" if command[-1] == moved else "sha256:a"
            return subprocess.CompletedProcess(command, 0, f"{image}\n", "")
        run.append(command)
        busy = "1.0.0" in command[2]
        return subprocess.CompletedProcess(command, 1 if busy else 0, "", "daemon is busy" if busy else "")

    dry = prune(Engine.TRTLLM, pins=pins, dry_run=True, runner=docker)
    assert run == []
    assert dry.kept == {
        "1.1.0": [f"pinned by {study}"],
        "1.2.0": ["used by long"],
        "1.4.0rc3": ["current", "used by follower", "used by study"],
    }  # 1.4.0 is not named by "1.4.0rc3"; previous 1.3.0 is its record and digest only
    assert sorted(item.split()[0] for item in dry.removed) == ["1.0.0", "1.3.0", "1.4.0"]

    report = prune(Engine.TRTLLM, pins=pins, runner=docker)
    assert sorted(item.split()[0] for item in report.removed) == ["1.3.0", "1.4.0"]
    assert sorted(map(list, run)) == [  # with its tag: the digest alone untags and frees nothing
        ["docker", "rmi", f"repo/trtllm-1.0.0@{DIGEST}", "repo/trtllm-1.0.0:1.0.0"],
        ["docker", "rmi", f"repo/trtllm-1.3.0@{DIGEST}", "repo/trtllm-1.3.0:1.3.0"],
        ["docker", "rmi", f"repo/trtllm-1.4.0@{DIGEST}"],  # its tag names another image now: left alone
    ]
    assert len(report.failed) == 1
    assert report.failed[0].startswith("1.0.0")
    assert "daemon is busy" in report.failed[0]
    assert [pulled(t) for t in ("1.3.0", "1.4.0", "1.0.0", "1.4.0rc3", "1.1.0", "1.2.0")] == [
        False, False, True, True, True, True,
    ]  # fmt: skip
    assert tried_tags(Engine.TRTLLM) >= {
        "1.0.0",
        "1.3.0",
        "1.4.0",
        "0.9.0",
    }  # records stay: they are the tried list

    gone = subprocess.CompletedProcess([], 1, "", "Error response from daemon: No such image: x")
    again = prune(Engine.TRTLLM, pins=pins, runner=lambda _c: gone)
    assert [item.split()[0] for item in again.removed] == ["1.0.0"]  # already gone counts as removed
    assert pulled("1.0.0") is False

    study.unlink()  # the study's pin file is gone: its pin no longer keeps 1.1.0, and prune may remove it
    assert "1.1.0" not in keep_list(Engine.TRTLLM, pins)
    after = prune(Engine.TRTLLM, pins=pins, dry_run=True, runner=docker)
    assert [item.split()[0] for item in after.removed] == ["1.1.0"]  # 1.0.0 is already off disk

    current = read_record(Engine.TRTLLM, "1.4.0rc3")
    assert current is not None
    write_record(
        current.model_copy(update={"tag": "1.4.1rc1"})
    )  # a retag of current's image, on no keep list
    twin = prune(Engine.TRTLLM, pins=pins, dry_run=True, runner=docker)
    assert not any(item.startswith("1.4.1rc1") for item in twin.removed)  # the kept image is never removed

    assert main(["engines", "prune", "--dry-run"]) == 0
    assert "kept trtllm 1.4.0rc3: current, used by follower, used by study" in capsys.readouterr().out


def test_engines_command_switches_and_lists(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    said = subprocess.CompletedProcess([], 0, "sha256:a\n", "")
    monkeypatch.setattr("localmodels.engines.run_command", lambda _c: said)
    make(Engine.SGLANG, "v0.5.22-cu130", GateVerdict.FAILED)
    assert main(["engines", "switch", "sglang", "v0.5.22-cu130"]) == 1
    assert "gate verdict is failed" in capsys.readouterr().err
    assert main(["engines", "switch", "sglang", "v0.5.22-cu130", "--override", "owner: 1"]) == 0
    assert main(["engines", "list"]) == 0
    line = capsys.readouterr().out.splitlines()[-1]
    assert line == (
        "sglang  v0.5.22-cu130  official  gate: failed  current, image on disk, switched by override  "
        "projects: none"
    )
    said = subprocess.CompletedProcess([], 1, "", "Error response from daemon: No such image: x")
    assert main(["engines", "list"]) == 0
    assert "image on disk" not in capsys.readouterr().out  # Docker's word over the record's
    assert record_path(Engine.SGLANG, "v0.5.22-cu130").is_file()


def test_switch_names_the_pull_command_when_the_image_is_not_on_disk(
    capsys: pytest.CaptureFixture[str],
) -> None:
    make(Engine.VLLM, "v0.33.0", pulled=False)  # a rollback to `previous`: record and digest only
    assert main(["engines", "switch", "vllm", "v0.33.0"]) == 0
    assert (
        "vllm v0.33.0: its image is not on disk; pull it with `localmodels engines pull vllm v0.33.0` "
        "(a CPU job) before a job uses it" in capsys.readouterr().out
    )
    make(Engine.VLLM, "v0.34.0")
    assert main(["engines", "switch", "vllm", "v0.34.0"]) == 0
    assert "pull it with" not in capsys.readouterr().out


def test_a_registered_pin_keeps_its_version_and_is_dropped_with_its_pin_file(state: Path) -> None:
    study = state / "study" / "pin.json"
    register = state / "engines" / "vllm" / "pins.json"
    write_text_atomically(study, "{}")
    for tag in ("v0.31.0", "v0.32.0", "v0.30.0", "v0.29.0"):
        make(Engine.VLLM, tag)
    assert switch(Engine.VLLM, "v0.32.0") is None
    assert register_pin(Engine.VLLM, "v0.30.0", study)
    assert register_pin(Engine.VLLM, "v0.31.0", study)  # one study, two models, two versions: both kept
    assert register_pin(Engine.VLLM, "v0.31.0", study)  # again: no duplicate
    assert pins_for(Engine.VLLM) == [Pin("v0.30.0", study), Pin("v0.31.0", study)]
    assert keep_list(Engine.VLLM)["v0.30.0"] == [f"pinned by {study}"]  # no pins passed: the register is read
    removed = prune(Engine.VLLM, dry_run=True).removed
    assert [item.split()[0] for item in removed] == ["v0.29.0"]  # the pinned v0.30.0 and v0.31.0 stay
    study.unlink()
    assert "v0.30.0" not in keep_list(Engine.VLLM)
    assert sorted(item.split()[0] for item in prune(Engine.VLLM, dry_run=True).removed) == [
        "v0.29.0",
        "v0.30.0",
        "v0.31.0",
    ]
    assert str(study) in json.loads(register.read_text())  # a dry run leaves the register as it is
    assert pins_for(Engine.VLLM) == []
    assert json.loads(register.read_text()) == {}  # dropped, not only hidden
    register.write_text("{", encoding="utf-8")  # damaged: never overwritten, and nothing is removed
    assert not register_pin(Engine.VLLM, "v0.30.0", study)
    assert register.read_text(encoding="utf-8") == "{"
    report = prune(Engine.VLLM, runner=lambda _c: pytest.fail("prune removed an image"))
    assert (report.removed, len(report.failed)) == ([], 1)
    assert "cannot be read, so nothing was removed" in report.failed[0]


GGUF_REVISION, FILE_REVISION = "c" * 40, "b" * 40
FILE_REPO = "org/Other-30B-A3B-NVFP4"  # not the refresh's measurement model, whose recipe is pinned
MEASURED = "nvidia/Qwen3-30B-A3B-NVFP4"  # the refresh's measurement model


def hub_cache(root: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A Hub cache holding one GGUF (a snapshot link to a blob named by its SHA-256); returns its spec."""
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    repo = root / "models--Qwen--Qwen3-30B-A3B-GGUF"
    (repo / "blobs").mkdir(parents=True)
    (repo / "snapshots" / GGUF_REVISION).mkdir(parents=True)
    (repo / "blobs" / ("1d" * 32)).write_text("weights", encoding="utf-8")
    (repo / "snapshots" / GGUF_REVISION / "q4.gguf").symlink_to(Path("../../blobs") / ("1d" * 32))
    return f"Qwen/Qwen3-30B-A3B-GGUF@{GGUF_REVISION}:q4.gguf"


def approve_args(gguf: str, evidence: Path, *, engine: str = "vllm", file: str | None = None) -> list[str]:
    return [
        "engines", "approve", "proj", "--gguf", gguf, "--engine", engine,
        "--file", file or f"{FILE_REPO}@{FILE_REVISION}", "--evidence", str(evidence),
    ]  # fmt: skip


def test_approve_refuses_what_it_cannot_trust_and_stores_one_approval_per_project_model_and_engine(
    state: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gguf = hub_cache(state / "hub", monkeypatch)
    evidence = state / "check.json"
    evidence.write_text("{}", encoding="utf-8")
    refusals = [
        (approve_args(gguf, evidence, engine="pytorch"), "not a container engine"),
        (approve_args(gguf, evidence, file=f"{FILE_REPO}@abc"), "40-character"),
        (approve_args(gguf.replace(GGUF_REVISION, "main"), evidence), "40-character"),
        (approve_args(gguf, state / "missing.json"), "does not exist"),
        (approve_args(gguf.replace("q4.gguf", "q8.gguf"), evidence), "hf download"),  # not in the Hub cache
        # the refresh's measurement model at another revision: its recipe serves 2538ded2, not this
        (approve_args(gguf, evidence, file=f"{MEASURED}@{FILE_REVISION}"), "approve that revision"),
    ]
    for argv, words in refusals:
        assert main(argv) == 1, argv
        err = capsys.readouterr().err
        assert err.startswith("not approving:")
        assert words in err
    assert read_approvals().approvals == []  # nothing was stored by a refusal

    assert main([*approve_args(gguf, evidence), "--dry-run"]) == 0  # checks and prints; stores nothing
    assert read_approvals().approvals == []
    assert main(approve_args(gguf, evidence)) == 0
    out = capsys.readouterr().out
    assert f"installed the recipe {engine_refresh.recipe_file(Engine.VLLM, FILE_REPO)}" in out
    assert "vllm has no `current` with its image on disk; the measurement waits" in out
    recipe = json.loads(engine_refresh.recipe_file(Engine.VLLM, FILE_REPO).read_text(encoding="utf-8"))
    assert (recipe["model"], recipe["model_revision"]) == (FILE_REPO, FILE_REVISION)
    (first,) = read_approvals().approvals
    assert first.evidence == str(evidence)
    assert len(first.evidence_sha256) == 64

    other = Approval.model_validate({**first.model_dump(), "engine": "sglang"})
    assert register_approval(other) is None
    assert register_approval(first.model_copy(update={"file_revision": "a" * 40})) is None  # replaces
    assert sorted((a.engine.value, a.file_revision[0]) for a in read_approvals().approvals) == [
        ("sglang", "b"),
        ("vllm", "a"),
    ]
    assert main(["engines", "approvals"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2
    # a second GGUF paired with the same container file is measured on the client too, apart from the first
    paired = first.model_copy(update={"gguf_file": "q5.gguf", "model_key": "k" * 16})
    assert register_approval(paired) is None
    labels = engine_refresh.same_client_targets()
    assert len(labels) == 3  # the fixed pair, q4 and q5
    assert {t.gguf.filename for t in labels.values()} >= {"q4.gguf", "q5.gguf"}
    assert {t.tokenizer for t in labels.values()} == {engine_refresh.MEASUREMENT_MODEL, first.file_repository}
    approvals_path = state / "engines" / "approvals.json"
    approvals_path.write_text('{"schema": 1, "approvals": [{}]}', encoding="utf-8")
    assert register_approval(first) is not None  # a damaged store is reported and never replaced
    assert approvals_path.read_text(encoding="utf-8") == '{"schema": 1, "approvals": [{}]}'


def test_an_approval_realizes_its_recipe_for_current_and_submits_the_measure_job(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make(Engine.VLLM, "v0.31.0")
    assert switch(Engine.VLLM, "v0.31.0") is None
    evidence = state / "check.json"
    evidence.write_text("{}", encoding="utf-8")
    approval = Approval(
        project="proj", model_key="k" * 16, gguf_repository="Qwen/Qwen3-30B-A3B-GGUF",
        gguf_revision=GGUF_REVISION, gguf_file="q4.gguf", engine=Engine.VLLM, file_repository=FILE_REPO,
        file_revision=FILE_REVISION, evidence=str(evidence), evidence_sha256="0" * 64, approved_at="now",
    )  # fmt: skip
    sparkrun = state / "sparkrun"
    sparkrun.write_text("#!/bin/sh\necho '{\"realized\": true}'\n", encoding="utf-8")
    sparkrun.chmod(0o755)
    submitted: list[list[str]] = []
    monkeypatch.setattr(retune, "_run_submit", lambda argv: (submitted.append(argv), ("4242", ""))[1])
    ok = subprocess.CompletedProcess([], 0, "", "")

    dry = engine_refresh.approve_measurement(
        approval, dry_run=True, sparkrun=lambda _v: sparkrun, docker=lambda _c: ok
    )
    assert submitted == []
    assert any(line.startswith("would realize the recipe for v0.31.0, then submit: ") for line in dry)
    assert not engine_refresh.recipe_file(Engine.VLLM, FILE_REPO).exists()  # a dry run writes nothing

    lines = engine_refresh.approve_measurement(approval, sparkrun=lambda _v: sparkrun, docker=lambda _c: ok)
    (argv,) = submitted
    assert f"submitted measure job 4242 (vllm v0.31.0 on {FILE_REPO})" in lines
    flat = " ".join(argv)
    assert "--class restart" in flat
    assert "--gpu" in flat
    assert "engine-measure --run" in flat
    assert "--engine vllm --tag v0.31.0 --mode approved" in flat
    assert f"--model {FILE_REPO}" in flat
    stored = read_record(Engine.VLLM, "v0.31.0")
    assert stored is not None
    assert json.loads(stored.recipes[FILE_REPO]) == {"realized": True}  # a measure job finds its recipe

    gone = subprocess.CompletedProcess([], 1, "", "No such image")
    waiting = engine_refresh.approve_measurement(
        approval, sparkrun=lambda _v: sparkrun, docker=lambda _c: gone
    )
    assert len(submitted) == 1  # an image removed from disk submits nothing
    assert "its image is not on disk; the measurement waits" in waiting[-1]
