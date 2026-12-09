"""Run a command-line agent (mini-swe-agent) as the solver of one EvoEval item.

Added for Harbor parity (branch ``harbor-parity-v2``). The agent gets the text that the
original runner sends to an API model, plus one line that says where the answer goes. It
works in an empty ``/workspace`` of a fresh Daytona sandbox, and its answer is the file
``/workspace/solution.py``. The sandbox keeps the agent's shell away from the machine that
runs the evaluation (and from the cached benchmark data).

The launch follows the built-in mini-swe-agent of Harbor 0.28.0, so that both parity sides
start the agent in the same way:

- sandbox: ``codegen/harbor_agent.Dockerfile`` (python:3.9.17-slim-bookworm, empty
  /workspace; the same file as the Harbor task's environment/Dockerfile), 1 CPU, 2 GB
  memory, 5 GB disk;
- install: the same system packages (curl, bash, build tools, git through apt-get when
  missing), then uv, Python 3.12 and ``mini-swe-agent==2.4.6`` as a uv tool;
- command: ``mini-swe-agent --yolo --model=<model> --task=<instruction> ... -c mini
  -c model.model_kwargs.timeout=3600 ... -c model.model_kwargs.max_tokens=32768 ...
  --exit-immediately`` with the same environment
  variables (OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_API_BASE, MSWEA_CONFIGURED,
  MSWEA_COST_TRACKING);
- network: open while the agent installs; while the agent works, only the model gateway;
- time limit: 900 s for the agent run.

Environment variables read here: DAYTONA_API_KEY, OPENAI_API_KEY (the key of the agent's
model), OPENAI_BASE_URL (the model gateway), HARBOR_PARITY_LOG_DIR (where the agent logs
go), HARBOR_PARITY_LABELS (optional JSON object of sandbox labels).
"""

import hashlib
import json
import os
import shlex
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from daytona import (
    CreateSandboxFromImageParams,
    Daytona,
    DaytonaConfig,
    Image,
    Resources,
    SessionExecuteRequest,
)

DOCKERFILE = Path(__file__).with_name("harbor_agent.Dockerfile")
MSWEA_VERSION = "2.4.6"
MSWEA_PYTHON = "3.12"
AGENT_TIMEOUT_SEC = 900
LITELLM_TIMEOUT_SEC = 3600
# The gateway's default output limit (8,192 tokens) cut some replies of the parity model, so
# both parity sides set max_tokens (Harbor: --ak max_tokens=32768).
MAX_TOKENS = 32768
ANSWER_PATH = "/workspace/solution.py"
AGENT_LOG_DIR = "/logs/agent"
INFRA_ATTEMPTS = 3

# Harbor: BaseInstalledAgent.ensure_system_dependencies(("curl", "bash", "build_tools", "git"))
SYSTEM_PACKAGES = [
    (("curl",), "curl"),
    (("bash",), "bash"),
    (("gcc", "make"), "build-essential"),
    (("git",), "git"),
]

# Harbor: MiniSweAgent.install()
INSTALL_COMMAND = (
    "set -euo pipefail; "
    "if ! command -v uv >/dev/null 2>&1; then"
    "  curl -LsSf https://astral.sh/uv/install.sh | sh;"
    " fi && "
    'if ! grep -q \'export PATH="$HOME/.local/bin:$PATH"\' "$HOME/.bashrc" 2>/dev/null; then'
    '  echo \'export PATH="$HOME/.local/bin:$PATH"\' >> "$HOME/.bashrc";'
    " fi && "
    'if [ -f "$HOME/.local/bin/env" ]; then source "$HOME/.local/bin/env"; fi && '
    'export PATH="$HOME/.local/bin:$PATH" && '
    f"uv python install {MSWEA_PYTHON} && "
    f"uv tool install --python {MSWEA_PYTHON} "
    f"mini-swe-agent=={MSWEA_VERSION} "
    "--with 'litellm[mcp]' --with orjson --with fastapi && "
    "mini-swe-agent --help"
)


class AgentInfrastructureError(RuntimeError):
    """The sandbox or the agent launch failed outside the agent's own work."""


def _run_command(sandbox, command, env=None, timeout_sec=None, cwd=None):
    """Run a command the way Harbor's Daytona environment does (bash -c in a session)."""
    session_id = str(uuid.uuid4())
    sandbox.process.create_session(session_id)
    command = f"bash -c {shlex.quote(command)}"
    if env:
        env_args = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        command = f"env {env_args} {command}"
    if timeout_sec:
        command = f"timeout {timeout_sec} {command}"
    if cwd:
        command = f"cd {cwd} && {command}"
    response = sandbox.process.execute_session_command(
        session_id, SessionExecuteRequest(command=command, run_async=True)
    )
    deadline = None if not timeout_sec else time.time() + timeout_sec + 60
    while True:
        cmd = sandbox.process.get_session_command(session_id, response.cmd_id)
        if cmd.exit_code is not None:
            break
        if deadline is not None and time.time() > deadline:
            break
        time.sleep(2)
    logs = sandbox.process.get_session_command_logs(session_id, response.cmd_id)
    return cmd.exit_code, (logs.stdout or ""), (logs.stderr or "")


def _labels():
    labels = {"autoadapter_job": "evoeval-original-side"}
    extra = os.environ.get("HARBOR_PARITY_LABELS")
    if extra:
        labels.update(json.loads(extra))
    return labels


def _agent_env(base_url):
    return {
        "OPENAI_API_BASE": base_url,
        "OPENAI_API_KEY": os.environ["OPENAI_API_KEY"],
        "OPENAI_BASE_URL": base_url,
        "MSWEA_CONFIGURED": "true",
        "MSWEA_COST_TRACKING": "ignore_errors",
    }


def _agent_command(instruction, model, session_name, base_url):
    config_flags = (
        "-c mini "
        f"-c model.model_kwargs.timeout={LITELLM_TIMEOUT_SEC} "
        f"-c {shlex.quote('model.model_kwargs.extra_headers.X-Session-ID=' + session_name)} "
        f"-c model.model_kwargs.max_tokens={MAX_TOKENS} "
        f"-c {shlex.quote('model.model_kwargs.api_base=' + base_url)} "
    )
    return (
        'if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; '
        'else export PATH="$HOME/.local/bin:$PATH"; fi; '
        f"mini-swe-agent --yolo --model={shlex.quote(model)} --task={shlex.quote(instruction)} "
        f"--output={AGENT_LOG_DIR}/mini-swe-agent.trajectory.json --cost-limit 0 "
        f"{config_flags}"
        f"--exit-immediately 2>&1 </dev/null | tee {AGENT_LOG_DIR}/mini-swe-agent.txt"
    )


def _attempt(daytona, instruction, model, log_dir, session_name):
    base_url = os.environ["OPENAI_BASE_URL"].rstrip("/")
    gateway_host = urlsplit(base_url).hostname
    timings = {}
    sandbox = None
    try:
        t0 = time.time()
        try:
            sandbox = daytona.create(
                CreateSandboxFromImageParams(
                    image=Image.from_dockerfile(DOCKERFILE),
                    resources=Resources(cpu=1, memory=2, disk=5),
                    labels=_labels(),
                    auto_stop_interval=60,
                    auto_delete_interval=0,
                    network_block_all=False,
                ),
                timeout=1200,
            )
        except Exception as exc:  # sandbox start is infrastructure
            raise AgentInfrastructureError(f"sandbox create: {exc}") from exc
        timings["environment_setup_sec"] = round(time.time() - t0, 1)

        t0 = time.time()
        _run_command(sandbox, f"mkdir -p {AGENT_LOG_DIR} /workspace")
        missing = []
        for commands, package in SYSTEM_PACKAGES:
            check = " && ".join(f"command -v {shlex.quote(c)} >/dev/null 2>&1" for c in commands)
            code, _, _ = _run_command(sandbox, check)
            if code != 0:
                missing.append(package)
        if missing:
            code, out, err = _run_command(
                sandbox,
                f"apt-get update && apt-get install -y {shlex.join(missing)}",
                env={"DEBIAN_FRONTEND": "noninteractive"},
            )
            if code != 0:
                raise AgentInfrastructureError(f"apt-get failed: {(out + err)[-2000:]}")
        code, out, err = _run_command(sandbox, INSTALL_COMMAND)
        (log_dir / "install.txt").write_text(out + err)
        if code != 0:
            raise AgentInfrastructureError(f"agent install failed: {(out + err)[-2000:]}")
        code, out, _ = _run_command(sandbox, 'export PATH="$HOME/.local/bin:$PATH"; uv tool list 2>/dev/null | grep mini-swe-agent')
        timings["agent_version"] = out.strip()
        timings["agent_setup_sec"] = round(time.time() - t0, 1)

        # Agent phase: only the model gateway (Harbor: [agent] network_mode = "no-network"
        # plus the inference host).
        sandbox.update_network_settings(
            network_block_all=False, domain_allow_list=gateway_host, network_allow_list=""
        )

        t0 = time.time()
        code, out, err = _run_command(
            sandbox,
            _agent_command(instruction, model, session_name, base_url),
            env=_agent_env(base_url),
            timeout_sec=AGENT_TIMEOUT_SEC,
        )
        timings["agent_execution_sec"] = round(time.time() - t0, 1)
        timings["agent_exit_code"] = code
        timings["agent_timed_out"] = code == 124 or code is None

        for name in ("mini-swe-agent.trajectory.json", "mini-swe-agent.txt"):
            try:
                data = sandbox.fs.download_file(f"{AGENT_LOG_DIR}/{name}")
                (log_dir / name).write_bytes(data)
            except Exception:
                pass
        code, _, _ = _run_command(sandbox, f"test -f {ANSWER_PATH}")
        if code == 0:
            answer = sandbox.fs.download_file(ANSWER_PATH).decode("utf-8", errors="replace")
            timings["answer_file"] = True
        else:
            answer = ""
            timings["answer_file"] = False
        return answer, timings
    finally:
        if sandbox is not None:
            try:
                daytona.delete(sandbox)
            except Exception:
                pass


def run_mini_swe_agent(instruction: str, model: str) -> str:
    """Return the content of /workspace/solution.py after the agent's run ("" if missing)."""
    key = hashlib.sha1(instruction.encode("utf-8")).hexdigest()[:16]
    log_root = Path(os.environ.get("HARBOR_PARITY_LOG_DIR", "harbor_parity_logs"))
    log_dir = log_root / key
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "instruction.md").write_text(instruction)

    daytona = Daytona(DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"]))
    errors = []
    for attempt in range(1, INFRA_ATTEMPTS + 1):
        try:
            answer, timings = _attempt(daytona, instruction, model, log_dir, f"evoeval-{key}-{attempt}__agent")
            timings["infra_attempts"] = attempt
            timings["infra_errors"] = errors
            (log_dir / "run.json").write_text(json.dumps(timings, indent=1))
            return answer
        except AgentInfrastructureError as exc:
            errors.append(str(exc)[:500])
            time.sleep(10)
    (log_dir / "run.json").write_text(json.dumps({"infra_errors": errors}, indent=1))
    raise AgentInfrastructureError(f"{INFRA_ATTEMPTS} attempts failed: {errors[-1]}")
