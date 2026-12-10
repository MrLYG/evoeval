> [!NOTE]
> **Branch `harbor-parity-v2`** is the original side of the parity experiment of the
> Harbor adapter `evoeval-autoadapter` (EvoEval_difficult). See
> [Harbor parity](#harbor-parity) at the end of this file.

# <img src="resources/butterfly_dark.png" width="32px" height="auto"> EvoEval: Evolving Coding Benchmarks via LLM

<p align="center">
    <a href="https://evo-eval.github.io/leaderboard.html"><img src="https://img.shields.io/badge/🏆-LeaderBoard-8e7cc3?style=for-the-badge"></a>
    <a href="https://evo-eval.github.io/visualization.html"><img src="https://img.shields.io/badge/🔮-Visualization-3d85c6?style=for-the-badge"></a>
    <a href="https://arxiv.org/abs/2403.19114"><img src="https://img.shields.io/badge/📃-Arxiv-b31b1b?style=for-the-badge"></a>
    <a href="https://huggingface.co/evoeval/"><img src="https://img.shields.io/badge/🤗-Huggingface-f59e0b?style=for-the-badge"></a>
    <a href="https://pypi.org/project/evoeval/"><img src="https://img.shields.io/badge/0.1.0-Pypi-3b719f?style=for-the-badge&logo=pypi"></a>
</p>

<p align="center">
    <big><a href="#-quick-start">⚡Quick Start</a></big> |
    <big><a href="#-benchmarks">🔠Benchmarks</a></big> |
    <big><a href="#-llm-generated-code">🤖LLM Generated Code</a></big> |
    <big><a href="#-citation">📝Citation</a></big> |
    <big><a href="#-acknowledgement">🙏Acknowledgement</a></big>
</p>

## <img src="resources/butterfly_dark.png" width="23px" height="auto"> About 

**EvoEval**<sup>1</sup> is a holistic benchmark suite created by _evolving_ **HumanEval** problems:
- 🔥 Contains **828** new problems across **5** 🌠 semantic-altering and **2** ⭐ semantic-preserving benchmarks
- 🔮 Allows evaluation/comparison across different **dimensions** and problem **types** (i.e., _Difficult_, _Creative_ or _Tool Use_ problems). See our [**visualization tool**](https://evo-eval.github.io/visualization.html) for ready-to-use comparison
- 🏆 Complete with [**leaderboard**](https://evo-eval.github.io/leaderboard.html), **groundtruth solutions**, **robust testcases** and **evaluation scripts** to easily fit into your evaluation pipeline
- 🤖 Generated LLM code samples from **>50** different models to save you time in running experiments

<sup>1</sup> coincidentally similar pronunciation with 😈 EvilEval

<p align="center">
<img src="./resources/example.gif" style="width:75%; margin-left: auto; margin-right: auto;">
</p>

Checkout our 📃 [paper](https://arxiv.org/abs/2403.19114) and [webpage](https://evo-eval.github.io) for more detail! 



## ⚡ Quick Start

Directly install the package:

```bash
pip install evoeval --upgrade
```

<details><summary>⏬ Nightly Version </summary>
<div>

```bash
pip install "git+https://github.com/evo-eval/evoeval.git" --upgrade
```

</div>
</details>

<details><summary>⏬ Local Repository</summary>
<div>

```bash
git clone https://github.com/evo-eval/evoeval.git
cd evoeval
export PYTHONPATH=$PYTHONPATH:$(pwd)
pip install -r requirements.txt
```

</div>
</details>

Now you are ready to download EvoEval benchmarks and perform evaluation!

### 🧑‍💻 Code generation

To download our benchmarks, simply use the following code snippet:

```python
from evoeval.data import get_evo_eval

evoeval_benchmark = "EvoEval_difficult" # you can pick from 7 different benchmarks!

problems = get_evo_eval(evoeval_benchmark)
```

For code generation and evaluation, we adopt the same style as [HumanEval+](https://github.com/evalplus/evalplus) and [HumanEval](https://github.com/openai/human-eval).

Implement the `GEN_SOLUTION` function by calling the LLM to produce the complete solution (include the function header + code) and save the samples to `{benchmark}_samples.jsonl`:

```python
from evoeval.data import get_evo_eval, write_jsonl

evoeval_benchmark = "EvoEval_difficult"

samples = [
    dict(task_id=task_id, solution=GEN_SOLUTION(problem["prompt"]))
    for task_id, problem in get_evo_eval(evoeval_benchmark).items()
]
write_jsonl(f"{evoeval_benchmark}_samples.jsonl", samples)
```

> [!TIP]
> 
> EvoEval `samples.jsonl` expects the solution field to contain the **complete** code implementation, this is 
> slightly different from the original HumanEval where the solution field only contains the function body.
> 
> If you want to follow exactly like HumanEval setup, checkout our 🤗 Huggingface [datasets](https://huggingface.co/evoeval), which can be directly ran with
> HumanEval evaluation [script](https://huggingface.co/evoeval)

### 🕵️ Evaluation

You can use our provided [docker](https://docs.docker.com/get-docker/) image:

```bash
docker run --rm -v $(pwd):/app evoeval/evoeval:latest --dataset EvoEval_difficult --samples EvoEval_difficult_samples.jsonl
```

Or run it locally:

```bash
evoeval.evaluate --dataset EvoEval_difficult --samples EvoEval_difficult_samples.jsonl
```

Or if you are using it as a local repository:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)
python evoeval/evaluate.py --dataset EvoEval_difficult --samples EvoEval_difficult_samples.jsonl
```

You should expect to see the following output (when evaluated on GPT-4):
```
Computing expected output...
Expected outputs computed in 11.24s
Reading samples...
100it [00:00, 164.16it/s]
100%|████████████████████████████████████████████████████████████████| 100/100 [00:07<00:00, 12.77it/s]
EvoEval_difficult
pass@1: 0.520 # for reference GPT-4 solves more than 80% of problems in HumanEval
```
This shows the pass@1 score for the EvoEval_difficult benchmark. You can use `--i-just-wanna-run` to recompute the evaluation result

> [!Note]
> 
> You can also evaluate the LLM solutions in a folder format with each subfolder contains
> the LLM solution for each problem in the benchmark
>
> For example, you can grab the [GPT-4 solutions](https://github.com/evo-eval/evoeval/releases/download/v0.1.0/gpt-4_temp_0.0.zip) in our [v0.1.0 release](https://github.com/evo-eval/evoeval/releases/tag/v0.1.0).
> After unzipping, you can run the following command:
> 
> ```bash
> evoeval.evaluate --dataset EvoEval_difficult --samples gpt-4_temp_0.0/EvoEval_difficult 
> ```
>
> to obtain the same result as above using `.jsonl`


## 🔠 Benchmarks

**EvoEval** contains **7** different benchmarks, each with a unique set of problems 
evolved from the original **HumanEval** problems. 🌠 denotes semantic-altering benchmarks, 
while ⭐ denotes semantic-preserving benchmarks.:

<details><summary><b>🌠EvoEval_difficult:</b></summary>
<div>

> Introduce complexity by adding additional constraints and requirements,
> replace commonly used requirements to less common ones, or add additional reasoning
> steps to the original problem.
</div>
</details>

<details><summary><b>🌠EvoEval_creative:</b></summary>
<div>

> Generate a more creative problem compared to the original through the use
> of stories or uncommon narratives.
</div>
</details>


<details><summary><b>🌠EvoEval_subtle:</b></summary>
<div>

> Make a subtle and minor change to the original problem such as inverting or
> replacing a requirement.
</div>
</details>


<details><summary><b>🌠EvoEval_combine:</b></summary>
<div>

> Combine two different problems by integrating the concepts from both problems. In order to select problems that make sense to combine, we apply a simple heuristic
> to combine only problems of the same type together categorized based on the type of
> input arguments in the original problem.
</div>
</details>

<details><summary><b>🌠EvoEval_tool_use:</b></summary>
<div>

> Produce a new problem containing a main problem and one or more helpers
> functions which can be used to solve it. Each helper function is fully implemented and
> provides hints or useful functionality for solving the main problem. The main problem
> does not explicitly reference individual helper functions, and we do not require the model
> to use the provided helpers.
</div>
</details>


<details><summary><b>⭐EvoEval_verbose:</b></summary>
<div>

> Reword the original docstring to be more verbose. These verbose docstrings
> can use more descriptive language to illustrate the problem, include detailed explanation
> of the example output, and provide additional hints.
</div>
</details>

<details><summary><b>⭐EvoEval_concise:</b></summary>
<div>

> Reword the original docstring to be more concise by removing unnecessary
> details and using concise language. Furthermore, simple examples that are not required
> to demonstrate edge cases may be removed.

</div>
</details>

For each problem in each **EvoEval** benchmark, we include the complete groundtruth as well as test cases for functional evaluation.

> [!Note]
> 
> **Problem Structure**
> 
> ```json
> {
> "task_id": "identifier string for the task",
> "entry_point": "name of the function",
> "prompt": "function signature with docstring",
> "canonical_solution": "groundtruth implementation",
> "inputs": "test inputs for each problem",
> "parent": "original HumanEval problem it evolved from",
> "main": "special field of EvoEval_tool_use to show just the main problem description",
> "helpers": "special field of EvoEval_tool_use to show the helper functions"
> }
> ```

## 🤖 LLM Generated Code

To view the performance of **>50** LLMs on the EvoEval benchmarks,
we provide a complete [leaderboard](https://evo-eval.github.io/leaderboard.html) as well as a 
[visualization tool](https://evo-eval.github.io/visualization.html) to compare the performance of different models.

Further, we also provide all code samples from LLMs on the **EvoEval** benchmarks:

* See the attachment of our [v0.1.0 release](https://github.com/evo-eval/evoeval/releases/tag/v0.1.0).

Each LLM generation is packaged in a zip file named like `{model_name}_temp_0.0.zip`. You can unzip the folder and obtain the
LLM generation for each of our 7 benchmarks + the original HumanEval problems. Note that we only evaluate the greedy output for each LLM.

## 📝 Citation

```bibtex
@article{evoeval,
  author    = {Xia, Chunqiu Steven and Deng, Yinlin and Zhang, Lingming},
  title     = {Top Leaderboard Ranking = Top Coding Proficiency, Always? EvoEval: Evolving Coding Benchmarks via LLM},
  year      = {2024},
  journal   = {arXiv preprint},
}
```

> [!Note]
> 
> The first two authors contributed equally to this work, with author order determined via [_Nigiri_](https://senseis.xmp.net/?Nigiri)

## 🙏 Acknowledgement

* [HumanEval](https://github.com/openai/human-eval)
* We especially thank [EvalPlus](https://github.com/evalplus/evalplus)

## Harbor parity

This branch runs EvoEval_difficult with the Claude Code agent as the solver, the
same agent that the Harbor adapter `evoeval-autoadapter` is checked with. Everything
else is the original code at `d5ca310`:

- `codegen/model.py`: `HarborClaudeCodeDecoder`, one more decoder (`--model
  claude-code--<model>`). It gives Claude Code the text that the API chat models get
  (`Please complete the following code snippet.` + the prompt in a code block) and one
  line: ``Save the completed code in the file `solution.py` in the current directory.``
  Claude Code runs in a new empty folder, with the command line and environment of
  Harbor's claude-code agent (harbor 0.28.0):
  `claude --verbose --output-format=stream-json --disallowedTools WebSearch,WebFetch
  --permission-mode=bypassPermissions --print`, instruction on stdin, timeout 900 s.
  The content of `solution.py` is the answer. As in the Harbor sandbox, the agent has
  no network except the model endpoint: Landlock allows TCP connections only to
  `tool/harbor_parity_proxy.py` (started by `tool/harbor_parity.py`), which accepts
  only `CONNECT <gateway>:443` and logs every request to `proxy.log`.
  Instruction files of parent folders (`AGENTS.md`, `CLAUDE.md`) are excluded with
  `claudeMdExcludes`, and a `.git` file that points nowhere keeps a repository above
  the run folder out of the agent's context. Linux Landlock (`codegen/landlock_exec.py`,
  no root needed) confines the agent and all its commands: they may write below the
  run folder and read the system folders, the Claude Code install and the agent's
  Python (`HARBOR_PARITY_AGENT_READ`), and nothing else on the machine, as in a
  sandbox (Linux 6.7 or newer for the TCP rule). torch, transformers and vLLM are
  optional imports.
- `tool/sanitize.py --whole-file`: the answer is a whole Python file, so the steps that
  cut a function out of a chat reply are left out (they would drop the agent's own
  imports and helper functions). The prompt's preamble still goes in front.
- `evoeval/data.py`: broken items of Difficult (issue #2, confirmed by the authors):
  EvoEval/73 is excluded (wrong reference; its docstring example is wrong too); the
  reference of EvoEval/23 ignores all whitespace; the reference of EvoEval/32 returns
  the zero it found (rounded to 2 decimals) when the endpoint signs differ, as its
  docstring says, instead of None (3 test inputs).
- The scorer (`evoeval/evaluate.py`, `evoeval/eval_test/`) is unchanged.
- `tool/harbor_parity.py`: runs `codegen/generate.py` (one process per item,
  `--id-range n n+1`), `tool/sanitize.py --whole-file` and `python -m evoeval.evaluate`
  (with a new cache folder), and writes `summary.json` (pass@1 and the status of each item).
- `tool/harbor_parity_score_daytona.py` (`--evaluate-on daytona`): the evaluator's time
  limit is max(1 s, 4 x the reference's time), so a slow answer can pass on one machine
  and fail on another (EvoEval/23 has a 10-million-character test). The parity runs
  score the original side with the unchanged `python -m evoeval.evaluate ... --parallel 1`
  in a Daytona sandbox with 1 CPU, 8 GB and the original's evaluation image, the
  hardware of the Harbor verifier.

Setup (Python 3.9.17, the version of the original's evaluation image):

```bash
uv venv --python 3.9.17 .venv-parity
uv pip install --python .venv-parity/bin/python -r tool/harbor_parity_requirements.txt
# Claude Code 2.1.340 with its own installer
curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s -- 2.1.340
```

Run (the gateway serves the model through the Anthropic messages API at its root):

```bash
export OPENAI_API_KEY=...            # key of the model gateway
export OPENAI_BASE_URL=https://.../v1
export HARBOR_PARITY_CLAUDE_BIN=$HOME/.local/bin/claude
# PATH for the agent's commands; put a Python 3.9.17 with the image's packages first
export HARBOR_PARITY_AGENT_PATH=/path/to/python3.9.17/bin:/usr/local/bin:/usr/bin:/bin
# read-only folders of that Python (for a venv: the venv and its base installation)
export HARBOR_PARITY_AGENT_READ=/path/to/venv:/path/to/base/python
# scoring in Daytona: a Python with the Daytona SDK and DAYTONA_API_KEY
export HARBOR_PARITY_DAYTONA_PYTHON=/path/to/python-with-daytona   # pip install "daytona[v0-sdk]==2.10.0"
.venv-parity/bin/python tool/harbor_parity.py --dataset EvoEval_difficult \
    --model deepseek-v4.1-flash --run-dir runs/run1 --workers 25 --evaluate-on daytona
```

`runs/run1/summary.json` holds pass@1 (x100) and the status of each item; the agent's
log and answer of each item are in `runs/run1/agent/`.

Parity results (EvoEval_difficult, 99 tasks, Claude Code 2.1.340, model
`deepseek-v4.1-flash`, served as `deepseek-v4-1-flash-261017`, 3 runs per side):

| Side | Runs (pass@1) | Mean ± sample SEM |
|---|---|---|
| This fork (original side) | 68.69, 69.70, 67.68 | 68.69 ± 0.58 |
| Harbor adapter `evoeval-autoadapter` | 69.70, 67.68, 67.68 | 68.35 ± 0.67 |

