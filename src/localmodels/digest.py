"""`localmodels digest run`: the monthly check of the sources that can change a serving or training rule.

No language model is involved: every source is checked with a fixed local check (``gh api``, PyPI JSON, plain
HTTP requests, host files) and filtered by paths and keywords, so a run is reproducible from ``.raw``.
Sources: strand B's table D1-D13 (``research-2026-10-18/b-community/report.md`` section 3.2), D15 (new
llama-cpp-python releases, D24), and D14, a
local one (no network): the newest ``localmodels refresh`` run.

Output, in the output directory: ``<date>.md`` (the note), ``.raw/<date>.json`` (every finding and failure)
and ``.state.json`` (what the next run compares with: ETags, versions, the last run time). A run of chosen
sources (``--source D12``, the weekly look for new models) names all three after them (``<date>-D12.md``,
``.raw/<date>-D12.json``, ``.state-D12.json``), so neither run shortens what the other reports. A second
run on one day adds to that day's files.

A finding line is ``- [K1,K2] D1 llama.cpp: <one-line finding> (<link>)``; ``rules show`` parses it.
A source whose check raises is listed under "Failed sources" and never stops the run; its next check looks
back to where the failed one did.
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from . import config
from .atomic import write_text_atomically
from .enums import WorkloadKind

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable

EXIT_OK = 0
EXIT_ERROR = 1

DEFAULT_OUT_DIR = Path.home() / "cache" / "localmodels" / "digests"
FIRST_RUN_DAYS = 35
HTTP_TIMEOUT_S = 30
BROWSER_AGENT = "Mozilla/5.0"
SHORT_SHA = 7
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
COMMITS_PER_PAGE = 100  # GitHub's largest page
RELEASES_PER_PAGE = 30  # GitHub's own default page

# What is watched (paths, repositories, keywords, organisations): config.digest_sources().
LLAMA_REPO = "ggml-org/llama.cpp"
DEPRECATION = re.compile("deprecat", re.IGNORECASE)
FORUM_URL = "https://forums.developer.nvidia.com/c/accelerated-computing/dgx-spark-gb10/719.json?order=created&page={page}"
FORUM_TOPIC_URL = "https://forums.developer.nvidia.com/t/{slug}/{id}"
SPARK_DOCS = (
    "https://docs.nvidia.com/dgx/dgx-spark/release-notes.html",
    "https://docs.nvidia.com/dgx/dgx-spark/known-issues.html",
)
NGC_VLLM_NOTES = "https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/index.html"
PYPI_JSON = "https://pypi.org/pypi/{package}/json"
PYPI_TORCH = PYPI_JSON.format(package="torch")
#: Its GitHub releases are one tag per hardware variant (-vulkan, -metal, ...); PyPI names the one version.
PYPI_LLAMA_CPP_PYTHON = PYPI_JSON.format(package="llama-cpp-python")
PYPI_RELEASE = "https://pypi.org/project/{package}/{version}/"  # the page a reader follows
TORCH_ARCH_FILE = ".ci/wheel/linux/build_env_setup.py"  # moved there by v2.15.0
AARCH64_ARCHS = re.compile(r'"aarch64"\s*:\s*\{([^}]*)\}')
SM121 = "121"
PLAYBOOK_REPO = "NVIDIA/dgx-spark-playbooks"
ARENA_REPO = "spark-arena/recipe-registry"
AWESOME_REPO = "bidual/awesome-dgx-spark"
HF_LIST_URL = "https://huggingface.co/api/models?author={org}&sort=createdAt&direction=-1&limit={limit}"
HF_MODEL_URL = "https://huggingface.co/api/models/{repo}?blobs=true"  # each file with its LFS SHA-256
HF_CACHE_PREFIX = "models--"
_SHA256 = re.compile(r"[0-9a-f]{64}")
HOST_UPGRADE_WORDS = re.compile(r"nvidia|cuda|dgx", re.IGNORECASE)
DGX_RELEASE = "/etc/dgx-release"
SPARK_TABLE = re.compile(r"DGX OS\s+([\d.]+)\s+NVIDIA GPU Driver\s+([\d.]+)\s+NVIDIA CUDA Toolkit\s+([\d.]+)")
TAGS = re.compile(r"<[^>]+>|\s+")


class Source(StrEnum):
    """The digest's sources: D1-D13, D15 and D16 look outside, D14 is this host's own refresh run."""

    D1 = "D1"
    D2 = "D2"
    D3 = "D3"
    D4 = "D4"
    D5 = "D5"
    D6 = "D6"
    D7 = "D7"
    D8 = "D8"
    D9 = "D9"
    D10 = "D10"
    D11 = "D11"
    D12 = "D12"
    D13 = "D13"
    D14 = "D14"
    D15 = "D15"
    D16 = "D16"


ALL_KINDS = tuple(WorkloadKind)
LLAMA_KINDS = (WorkloadKind.K1, WorkloadKind.K2, WorkloadKind.K3)
TORCH_KINDS = (
    WorkloadKind.K4,
    WorkloadKind.K5,
    WorkloadKind.K6,
    WorkloadKind.K8,
    WorkloadKind.K9,
    WorkloadKind.K10,
    WorkloadKind.K11,
)
SERVING_KINDS = (WorkloadKind.K1, WorkloadKind.K2)
MODEL_KINDS = (
    WorkloadKind.K1,
    WorkloadKind.K2,
    WorkloadKind.K4,
    WorkloadKind.K5,
    WorkloadKind.K6,
    WorkloadKind.K11,
)

LINE_RE = re.compile(
    r"^- \[(?P<kinds>K\d+(?:,K\d+)*)\] (?P<source>D\d+) (?P<name>.+?): (?P<text>.*) \((?P<link>.*)\)$"
)


@dataclass(frozen=True)
class Finding:
    """One finding of a source: a one-line text and the link to read."""

    text: str
    link: str


class Net(Protocol):
    """What a check may touch: GitHub, plain HTTP, host files and commands (a test replaces it)."""

    def gh_json(self, endpoint: str) -> Any:
        """The JSON of a GitHub REST endpoint."""
        ...

    def gh_text(self, endpoint: str) -> str:
        """The raw text of a GitHub contents endpoint."""
        ...

    def get(self, url: str, *, browser: bool = False) -> str:
        """The body of a GET; ``browser`` sends a browser user agent."""
        ...

    def head(self, url: str) -> dict[str, str]:
        """The response headers of a HEAD, names in lower case."""
        ...

    def read(self, path: str) -> str:
        """A host file's text."""
        ...

    def run(self, argv: list[str]) -> str:
        """A host command's output."""
        ...


class LiveNet:
    """The real thing: ``gh api``, urllib, host files and commands."""

    def gh_json(self, endpoint: str) -> Any:  # noqa: D102
        return json.loads(self.run(["gh", "api", endpoint]))

    def gh_text(self, endpoint: str) -> str:  # noqa: D102
        return self.run(["gh", "api", endpoint, "-H", "Accept: application/vnd.github.raw"])

    def get(self, url: str, *, browser: bool = False) -> str:  # noqa: D102
        request = urllib.request.Request(url, headers={"User-Agent": BROWSER_AGENT} if browser else {})  # noqa: S310
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:  # noqa: S310
            return str(response.read().decode("utf-8", "replace"))

    def head(self, url: str) -> dict[str, str]:  # noqa: D102
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": BROWSER_AGENT})  # noqa: S310
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:  # noqa: S310
            return {k.lower(): v for k, v in response.headers.items()}

    def read(self, path: str) -> str:  # noqa: D102
        return Path(path).read_text(encoding="utf-8")

    def run(self, argv: list[str]) -> str:  # noqa: D102
        done = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=120)  # noqa: S603
        return done.stdout


def _all_pages(fetch: Callable[[int], list[Any]], first: int, last: Callable[[list[Any]], bool]) -> list[Any]:
    """The items of every page from number ``first``, up to an empty one or the one ``last`` accepts.

    Raises:
        ValueError: the list did not end within ``max_pages`` pages; a cut list is never returned as whole.
    """
    items: list[Any] = []
    most = config.digest_sources().max_pages
    for number in range(first, first + most):
        page = fetch(number)
        items += page
        if not page or last(page):
            return items
    msg = f"the list did not end within {most} pages: raise max_pages in digest_sources.toml"
    raise ValueError(msg)


@dataclass
class Context:
    """What one check gets: the network, the time of the last run, and its own state from the last run."""

    net: Net
    since: str
    mem: dict[str, Any] = field(default_factory=dict)

    def commits(self, repo: str, path: str | None = None) -> list[Any]:
        """The commits of ``repo`` (under ``path``) since the last run."""
        query = f"since={self.since}&per_page={COMMITS_PER_PAGE}" + (f"&path={path}" if path else "")
        return _all_pages(
            lambda number: self.net.gh_json(f"repos/{repo}/commits?{query}&page={number}"),
            1,
            last=lambda page: len(page) < COMMITS_PER_PAGE,
        )

    def new_releases(self, repo: str) -> list[Any]:
        """The releases of ``repo`` published since the last run."""
        query = f"per_page={RELEASES_PER_PAGE}"
        releases = _all_pages(
            lambda number: self.net.gh_json(f"repos/{repo}/releases?{query}&page={number}"),
            1,
            last=lambda page: (page[-1].get("published_at") or "") <= self.since,
        )
        return [r for r in releases if (r.get("published_at") or "") > self.since]

    def changed(self, key: str, value: str) -> bool:
        """Whether ``value`` differs from what the last run stored under ``key``; stores it."""
        previous = self.mem.get(key)
        self.mem[key] = value
        return previous is not None and previous != value


def _title(commit: Any) -> str:
    return str(commit["commit"]["message"]).splitlines()[0]


def _commit_findings(
    commits: list[Any], prefix: str, *, keywords: re.Pattern[str] | None = None
) -> list[Finding]:
    return [
        Finding(f"{prefix}{_title(c)}", c["html_url"])
        for c in commits
        if keywords is None or keywords.search(_title(c))
    ]


def _release_findings(
    ctx: Context, repos: tuple[str, ...], *, pattern: re.Pattern[str] | None
) -> list[Finding]:
    """A line per new release (all of them with no ``pattern``), else per match in the body."""
    found: list[Finding] = []
    for repo in repos:
        for release in ctx.new_releases(repo):
            tag = release.get("tag_name", "?")
            if pattern is None:
                found.append(Finding(f"{repo} {tag}", release["html_url"]))
                continue
            hits = sorted({m.group(0).lower() for m in pattern.finditer(release.get("body") or "")})
            if hits:
                found.append(Finding(f"{repo} {tag} mentions {', '.join(hits)}", release["html_url"]))
    return found


def _installed_llama_commit(net: Net) -> str:
    """The build ``current`` points to (what projects run); else the hand-made build's commit."""
    from .llama_builds import current_commit, llama_home, reference_checkout  # noqa: PLC0415 - llama_builds does not import this

    return (
        current_commit(llama_home())
        or net.run(["git", "-C", str(reference_checkout()), "rev-parse", "HEAD"]).strip()
    )


def check_llama_cpp(ctx: Context) -> list[Finding]:
    """D1: commits ahead of the installed build, and the keyword-matching ones on the watched paths."""
    installed = _installed_llama_commit(ctx.net)
    compare = ctx.net.gh_json(f"repos/{LLAMA_REPO}/compare/{installed}...master?per_page=1")
    found = [
        Finding(
            f"master is {compare['ahead_by']} commits ahead of the installed {installed[:SHORT_SHA]}",
            compare["html_url"],
        )
    ]
    seen: set[str] = set()
    watched = config.digest_sources()
    for path in watched.llama_paths:
        for commit in ctx.commits(LLAMA_REPO, path):
            if commit["sha"] in seen or not watched.llama_title_words.search(_title(commit)):
                continue
            seen.add(commit["sha"])
            red = "RED " if DEPRECATION.search(_title(commit)) else ""
            found.append(Finding(f"{red}{_title(commit)} [{path}]", commit["html_url"]))
    return found


def check_llama_bench_numbers(ctx: Context) -> list[Finding]:
    """D2: any new commit under the maintainer's Spark numbers."""
    return _commit_findings(ctx.commits(LLAMA_REPO, "benches/dgx-spark"), "maintainer's Spark numbers: ")


def check_llama_discussions(ctx: Context) -> list[Finding]:
    """D3: the watched discussions updated since the last run."""
    found = []
    for number in config.digest_sources().llama_discussions:
        item = ctx.net.gh_json(f"repos/{LLAMA_REPO}/discussions/{number}")
        if item["updated_at"] > ctx.since:
            found.append(Finding(f"#{number} updated: {item['title']}", item["html_url"]))
    return found


def _pypi_version(ctx: Context, url: str) -> str:
    """The newest release PyPI lists at ``url`` (a package's JSON page)."""
    return str(json.loads(ctx.net.get(url))["info"]["version"])


def check_pytorch(ctx: Context) -> list[Finding]:
    """D4: a new PyTorch minor, 121 in the aarch64 arch set, and new GB10 issues."""
    version = _pypi_version(ctx, PYPI_TORCH)
    minor = ".".join(version.split(".")[:2])
    found = []
    if ctx.changed("minor", minor):
        found.append(Finding(f"new minor {minor} (release {version}): PyTorch rules DUE", PYPI_TORCH))
    source = ctx.net.gh_text(f"repos/pytorch/pytorch/contents/{TORCH_ARCH_FILE}?ref=v{version}")
    arch_sets = [set(re.findall(r"\d+", m)) for m in AARCH64_ARCHS.findall(source)]
    if not arch_sets:
        msg = f"no aarch64 arch set found in {TORCH_ARCH_FILE} at v{version}"
        raise ValueError(msg)
    if any(SM121 in archs for archs in arch_sets):
        found.append(
            Finding(
                f"{SM121} is in the aarch64 arch set of v{version}: the warning caveat can be retired",
                f"https://github.com/pytorch/pytorch/blob/v{version}/{TORCH_ARCH_FILE}",
            )
        )
    query = urllib.parse.quote(f'repo:pytorch/pytorch "DGX Spark" created:>={ctx.since[:10]}')
    for issue in ctx.net.gh_json(f"search/issues?q={query}")["items"]:
        found.append(Finding(f"issue: {issue['title']}", issue["html_url"]))  # noqa: PERF401
    return found


def check_llama_cpp_python(ctx: Context) -> list[Finding]:
    """D15: a new llama-cpp-python release; projects upgrade it themselves (D24), then re-tune (D2)."""
    version = _pypi_version(ctx, PYPI_LLAMA_CPP_PYTHON)
    if not ctx.changed("version", version):
        return []
    text = f"release {version}: a project that upgrades it gets its models re-tuned (D2, D24)"
    return [Finding(text, PYPI_RELEASE.format(package="llama-cpp-python", version=version))]


def check_libraries(ctx: Context) -> list[Finding]:
    """D5: releases of the watched libraries (torchao, TransformerEngine, ...) that mention GB10."""
    watched = config.digest_sources()
    return _release_findings(ctx, watched.library_repos, pattern=watched.gb10_words)


def check_engines(ctx: Context) -> list[Finding]:
    """D6: a new vLLM, SGLang or TRT-LLM version, and a change of the NGC vLLM release-notes index."""
    found = _release_findings(ctx, config.digest_sources().engine_repos, pattern=None)
    if ctx.changed("ngc_etag", ctx.net.head(NGC_VLLM_NOTES).get("etag", "")):
        found.append(Finding("NGC vLLM release-notes index changed", NGC_VLLM_NOTES))
    return found


def check_spark_docs(ctx: Context) -> list[Finding]:
    """D7: the two NVIDIA Spark pages changed (ETag), and the OS/driver/CUDA row of the release notes."""
    found = []
    for url in SPARK_DOCS:
        headers = ctx.net.head(url)
        stamp = headers.get("etag", "") or headers.get("last-modified", "")
        if ctx.changed(f"etag:{url}", stamp):
            found.append(Finding(f"page changed (last modified {headers.get('last-modified', '?')})", url))
    text = TAGS.sub(" ", ctx.net.get(SPARK_DOCS[0]))
    if (row := SPARK_TABLE.search(text)) and ctx.changed("table", "/".join(row.groups())):
        found.append(
            Finding("release table now: DGX OS {}, driver {}, CUDA {}".format(*row.groups()), SPARK_DOCS[0])
        )
    return found


def check_forum(ctx: Context) -> list[Finding]:
    """D8: new topics of the DGX Spark category whose title matches the keywords."""
    topics = _all_pages(
        lambda number: json.loads(ctx.net.get(FORUM_URL.format(page=number), browser=True))["topic_list"][
            "topics"
        ],
        0,
        last=lambda page: page[-1]["created_at"] <= ctx.since,
    )
    return [
        Finding(t["title"], FORUM_TOPIC_URL.format(slug=t["slug"], id=t["id"]))
        for t in topics
        if t["created_at"] > ctx.since and config.digest_sources().forum_words.search(t["title"])
    ]


def check_playbooks(ctx: Context) -> list[Finding]:
    """D9: new commits under the playbook folders we follow."""
    found: list[Finding] = []
    for folder in config.digest_sources().playbook_dirs:
        found += _commit_findings(ctx.commits(PLAYBOOK_REPO, f"nvidia/{folder}"), f"playbook {folder}: ")
    return found


def check_arena(ctx: Context) -> list[Finding]:
    """D10: Spark Arena benchmarking profile commits and new releases of its tools."""
    found = _commit_findings(ctx.commits(ARENA_REPO, "benchmarking"), "benchmarking profile: ")
    return found + _release_findings(ctx, config.digest_sources().arena_tools, pattern=None)


def check_awesome(ctx: Context) -> list[Finding]:
    """D11: new commits of the curated index."""
    return _commit_findings(ctx.commits(AWESOME_REPO), "")


def check_models(ctx: Context) -> list[Finding]:
    """D12: models that appeared since the last run, by the organisations and in the families we serve.

    The Hub gives the day a repository was created, not the day it became public, and a release is often
    created weeks before that. So a model is new when the last run did not see it (its state keeps the names),
    looking back ``hf_late_publish_days`` before that run; the first run, with no names yet, goes by the
    creation date.

    Raises:
        ValueError: an organisation's list ended before the look-back did, or held no model at all (each one
            watched has some, so an empty answer is a failed look, not a quiet week).
    """
    watched = config.digest_sources()
    since = datetime.strptime(ctx.since, TIME_FORMAT).replace(tzinfo=UTC)
    oldest = (since - timedelta(days=watched.hf_late_publish_days)).strftime(TIME_FORMAT)
    known: list[str] | None = ctx.mem.get("seen")
    seen, found = [], []
    for org in watched.hf_orgs:
        models = json.loads(ctx.net.get(HF_LIST_URL.format(org=org, limit=watched.hf_models_per_org)))
        if not models:
            msg = f"the Hub lists no model of {org}: check its name in hf_orgs (digest_sources.toml)"
            raise ValueError(msg)
        if len(models) == watched.hf_models_per_org and models[-1]["createdAt"] > oldest:
            msg = f"{org}'s {len(models)} newest models do not reach {oldest}: raise hf_models_per_org"
            raise ValueError(msg)
        for model in models:
            name, created = model["id"], model["createdAt"]
            if created <= oldest or not watched.hf_families.search(name):
                continue
            seen.append(name)
            if created > ctx.since if known is None else name not in known:
                found.append(Finding(f"new model {name}", f"https://huggingface.co/{name}"))
    ctx.mem["seen"] = seen
    return found


def _cached_repos(hub: Path) -> dict[str, Path]:
    """Each model repository in the Hub cache and its newest snapshot (by folder time): what is on disk.

    A snapshot named only by a branch other than main (``refs/pr/N``: transformers fetches safetensors from a
    conversion pull request) is left out: its files were never on main, so they cannot have left it.
    """
    repos = {}
    for folder in sorted(hub.glob(f"{HF_CACHE_PREFIX}*")):
        refs = folder / "refs"
        side = {r.read_text().strip() for r in refs.rglob("*") if r.is_file() and r != refs / "main"}
        side -= {(refs / "main").read_text().strip()} if (refs / "main").is_file() else set()
        snapshots = [s for s in (folder / "snapshots").glob("*") if s.is_dir() and s.name not in side]
        if snapshots:
            repo = folder.name.removeprefix(HF_CACHE_PREFIX).replace("--", "/", 1)
            repos[repo] = max(snapshots, key=lambda s: s.stat().st_mtime)
    return repos


def _lfs_files(snapshot: Path) -> dict[str, str]:
    """The snapshot's large files, path -> SHA-256: the blob name the Hub cache gives an LFS file."""
    from .pull import _repo_blob_name  # noqa: PLC0415 - the digest CLI imports no model code to start

    found = {}
    for path in snapshot.rglob("*"):
        if _SHA256.fullmatch(name := _repo_blob_name(path)):
            found[path.relative_to(snapshot).as_posix()] = name
    return found


def check_cached_models(ctx: Context) -> list[Finding]:
    """D16: model files on disk that the Hub has since replaced or removed on the main branch.

    A repository whose files changed in place (a re-quantised upload under the same name) is not a new
    model, so D12 never sees it. Compares the large files of each cached repository's newest snapshot with
    ``main``; a README edit changes nothing. Reported once per state of ``main``; a repository the Hub would
    not answer for is named, not hidden.
    """
    from .pull import _default_hub_cache  # noqa: PLC0415 - the digest CLI imports no model code to start

    hub = _default_hub_cache()
    repos = _cached_repos(hub)
    if not repos:
        msg = f"no model in the Hugging Face cache at {hub}"
        raise FileNotFoundError(msg)
    found, unanswered = [], []
    for repo, snapshot in repos.items():
        try:
            info = json.loads(ctx.net.get(HF_MODEL_URL.format(repo=repo)))
        except (OSError, ValueError) as exc:  # urllib's errors are OSErrors; a body that is not JSON
            unanswered.append(f"{repo} ({type(exc).__name__})")
            continue
        main = {s["rfilename"]: (s.get("lfs") or {}).get("sha256", "") for s in info.get("siblings", [])}
        local = _lfs_files(snapshot)
        stale = sorted(path for path, sha in local.items() if main.get(path) != sha)
        head = str(info.get("sha", ""))
        if stale and ctx.mem.get(repo) != head:
            what = f"{len(stale)} of the {len(local)} large files on disk (snapshot {snapshot.name[:7]})"
            found.append(
                Finding(
                    f"{repo}: {what} replaced or removed on main {head[:7]}, e.g. {stale[0]}",
                    f"https://huggingface.co/{repo}/commits/main",
                )
            )
        ctx.mem[repo] = head
    if len(unanswered) == len(repos):
        msg = f"the Hub answered for none of the {len(repos)} cached repositories"
        raise ConnectionError(msg)
    if unanswered:
        found.append(Finding(f"not checked, the Hub did not answer: {', '.join(unanswered)}", HF_MODEL_URL))
    return found


def check_refresh(_ctx: Context) -> list[Finding]:
    """D14: what the newest ``localmodels refresh`` run did with its candidate, and the rules it measured."""
    from .refresh import headline, newest_view, rules_line  # noqa: PLC0415 - refresh imports rules, which imports this

    view = newest_view()
    if view is None:
        return []
    link = str(view.folder)
    lines = [headline(view), rules_line(view)]
    if view.run is not None and (view.run.engines or view.run.engine_reports):
        from .engine_refresh import engine_lines  # noqa: PLC0415 - the container engines load only when a run walked them

        lines += engine_lines(view)
    return [Finding(text, link) for text in lines if text]


def check_host(ctx: Context) -> list[Finding]:
    """D13: a changed host component (DGX OS, driver, kernel) and the upgradable NVIDIA/CUDA/DGX packages."""
    now = {
        "dgx_os": ctx.net.read(DGX_RELEASE).strip(),
        "driver": ctx.net.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).strip(),
        "kernel": ctx.net.run(["uname", "-r"]).strip(),
    }
    found = [
        Finding(f"{name} changed to {value}: rules that depend on it are STALE", "host")
        for name, value in now.items()
        if ctx.changed(name, value)
    ]
    upgrades = ctx.net.run(["apt", "list", "--upgradable"]).splitlines()
    found += [
        Finding(f"upgradable: {u.split('/')[0]}", "apt list --upgradable")
        for u in upgrades
        if HOST_UPGRADE_WORDS.search(u)
    ]
    return found


@dataclass(frozen=True)
class SourceSpec:
    """A source's display name, the workload kinds it touches and its check."""

    name: str
    kinds: tuple[WorkloadKind, ...]
    check: Callable[[Context], list[Finding]]
    local: bool = False  # reads this host's files only, so it cannot fail with the network down


SOURCES: dict[Source, SourceSpec] = {
    Source.D1: SourceSpec("llama.cpp", LLAMA_KINDS, check_llama_cpp),
    Source.D2: SourceSpec("llama.cpp", LLAMA_KINDS, check_llama_bench_numbers),
    Source.D3: SourceSpec("llama.cpp", LLAMA_KINDS, check_llama_discussions),
    Source.D4: SourceSpec("PyTorch", TORCH_KINDS, check_pytorch),
    Source.D5: SourceSpec("PyTorch libraries", TORCH_KINDS, check_libraries),
    Source.D6: SourceSpec("vLLM/SGLang/TRT-LLM", (WorkloadKind.K2, WorkloadKind.K11), check_engines),
    Source.D7: SourceSpec("NVIDIA docs", ALL_KINDS, check_spark_docs),
    Source.D8: SourceSpec("NVIDIA forum", SERVING_KINDS, check_forum),
    Source.D9: SourceSpec("NVIDIA playbooks", SERVING_KINDS, check_playbooks),
    Source.D10: SourceSpec("Spark Arena", SERVING_KINDS, check_arena),
    Source.D11: SourceSpec("awesome-dgx-spark", SERVING_KINDS, check_awesome),
    Source.D12: SourceSpec("model releases", MODEL_KINDS, check_models),
    Source.D13: SourceSpec("this host", ALL_KINDS, check_host),
    Source.D14: SourceSpec("llama.cpp refresh", LLAMA_KINDS, check_refresh, local=True),
    Source.D15: SourceSpec("llama-cpp-python", LLAMA_KINDS, check_llama_cpp_python),
    Source.D16: SourceSpec("models on disk", MODEL_KINDS, check_cached_models),
}


def format_line(source: Source, finding: Finding) -> str:
    """The note's finding line, the format ``localmodels rules show`` parses."""
    spec = SOURCES[source]
    kinds = ",".join(spec.kinds)
    return f"- [{kinds}] {source} {spec.name}: {finding.text} ({finding.link})"


@dataclass
class Outcome:
    """One source's result: its findings, or why its check failed; and the time it looked back to."""

    findings: list[Finding] = field(default_factory=list)
    failed: str | None = None
    since: str = ""


def run_sources(
    net: Net, state: dict[str, Any], since: str, sources: tuple[Source, ...] = tuple(SOURCES)
) -> dict[Source, Outcome]:
    """Check ``sources``; one that raises is recorded as failed, its stored state left as it was.

    ``state["failed_since"]`` keeps the time a failed source looked back to, for its next check to start from.
    """
    outcomes: dict[Source, Outcome] = {}
    failed_since: dict[str, str] = state.setdefault("failed_since", {})
    for source in sources:
        start = failed_since.get(source, since)
        ctx = Context(net, start, dict(state.get(source, {})))
        try:
            findings = SOURCES[source].check(ctx)
        except Exception as exc:  # noqa: BLE001  one broken source never stops the run
            outcomes[source] = Outcome(failed=f"{type(exc).__name__}: {exc}", since=start)
            failed_since[source] = start
            continue
        outcomes[source] = Outcome(findings=findings, since=start)
        state[source] = ctx.mem
        failed_since.pop(source, None)
    return outcomes


def _add_earlier(raw_path: Path, outcomes: dict[Source, Outcome]) -> None:
    """Put the findings of the day's earlier run (``raw_path``) before this run's, and its look-back times.

    That run moved the last-run time on, so its findings are in no later run: overwriting would lose them.
    """
    if not raw_path.is_file():
        return
    earlier = json.loads(raw_path.read_text())
    for source, outcome in outcomes.items():
        if (before := earlier["sources"].get(source)) is None:
            continue
        found = [Finding(**f) for f in before["findings"]]
        outcome.findings = found + [f for f in outcome.findings if f not in found]
        outcome.since = min(outcome.since, before.get("since", outcome.since))


def render_note(day: str, since: str, outcomes: dict[Source, Outcome]) -> str:
    """The dated note: finding lines, then quiet sources, then failed sources."""
    lines = [f"# localmodels digest {day}", "", f"Changes since {since}."]
    further = [f"{s} {SOURCES[s].name} since {o.since}" for s, o in outcomes.items() if "" < o.since < since]
    if further:
        lines.append(f"After a failed check, looked back further: {', '.join(further)}.")
    lines += ["", "## Findings", ""]
    body: list[str] = []
    most = config.digest_sources().max_lines_per_source
    for source, outcome in outcomes.items():
        body += [format_line(source, f) for f in outcome.findings[:most]]
        if (hidden := len(outcome.findings) - most) > 0:
            body.append(format_line(source, Finding(f"{hidden} more in the raw file", ".raw")))
    lines += body or ["None."]
    quiet = [f"{s} {SOURCES[s].name}" for s, o in outcomes.items() if o.failed is None and not o.findings]
    if quiet:
        lines += ["", "## Quiet sources", "", *[f"- {q}" for q in quiet]]
    failed = [f"- {s} {SOURCES[s].name}: {o.failed}" for s, o in outcomes.items() if o.failed is not None]
    if failed:
        lines += ["", "## Failed sources", "", *failed]
    return "\n".join(lines) + "\n"


def run_digest(net: Net, out_dir: Path, now: datetime, only: frozenset[Source] = frozenset()) -> int:
    """Run all sources, or ``only`` some; write the note, the raw file and the state those runs share.

    Exit 1 if every network source of the run failed (every source, when it has no network source).
    """
    sources = tuple(s for s in SOURCES if not only or s in only)
    label = "".join(f"-{s}" for s in sources) if only else ""
    state_path = out_dir / f".state{label}.json"
    state: dict[str, Any] = json.loads(state_path.read_text()) if state_path.is_file() else {}
    since = state.get("last_run") or (now - timedelta(days=FIRST_RUN_DAYS)).strftime(TIME_FORMAT)
    outcomes = run_sources(net, state, since, sources)
    day = now.strftime("%Y-%m-%d")
    state["last_run"] = now.strftime(TIME_FORMAT)
    note, raw_path = out_dir / f"{day}{label}.md", out_dir / ".raw" / f"{day}{label}.json"
    _add_earlier(raw_path, outcomes)
    since = max(o.since for o in outcomes.values())  # a source that failed before looked back further
    write_text_atomically(note, render_note(day, since, outcomes))
    raw = {"date": day, "since": since, "sources": {s: asdict(o) for s, o in outcomes.items()}}
    write_text_atomically(raw_path, json.dumps(raw, indent=2) + "\n")
    write_text_atomically(state_path, json.dumps(state, indent=2, sort_keys=True) + "\n")
    failed = sum(o.failed is not None for o in outcomes.values())
    network = [o for s, o in outcomes.items() if not SOURCES[s].local]
    findings = sum(len(o.findings) for o in outcomes.values())
    print(f"digest {day}{label}: {findings} findings, {failed} of {len(outcomes)} sources failed -> {note}")  # noqa: T201
    judged = network or list(outcomes.values())
    return EXIT_ERROR if all(o.failed is not None for o in judged) else EXIT_OK


def cmd_digest_run(args: argparse.Namespace) -> int:
    """Run the digest against the live sources."""
    return run_digest(LiveNet(), Path(args.out).expanduser(), datetime.now(UTC), frozenset(args.source))


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``digest run`` to the command line."""
    digest_p = subparsers.add_parser("digest", help="monthly check of the sources that can change a rule")
    digest_sub = digest_p.add_subparsers(dest="digest_command", required=True)
    run_p = digest_sub.add_parser("run", help="check the sources and write the dated note")
    run_p.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="output directory (default: %(default)s)")
    run_p.add_argument(
        "--source",
        action="append",
        type=Source,
        default=[],
        metavar="D12",
        help="check this source only (repeatable), with its own files and last-run time (default: all)",
    )
    run_p.set_defaults(fn=cmd_digest_run)
