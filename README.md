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

## 🚢 Harbor parity (branch `harbor-parity-v2`)

This branch adds one solver to EvoEval's runner so that the [Harbor](https://github.com/harbor-framework/harbor) adapter of EvoEval_difficult (`evoeval-autoadapter`) can be compared with the original. Everything else is EvoEval as published (commit `d5ca310`, data release `v0.1.0`).

What the branch adds:

- `codegen/model.py`: `make_model("mini-swe-agent")`, a decoder that runs the command-line agent [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) 2.4.6 instead of one model call. The agent gets EvoEval's user message for API models (`Please complete the following code snippet.` + the prompt in a code block) and the line ``Save the completed code snippet to `/workspace/solution.py`.``; its reply is the content of that file. The local-model stack (torch, transformers, vllm) is optional for the API and agent decoders.
- `codegen/harbor_agent.py`, `codegen/harbor_agent.Dockerfile`: run the agent in a fresh [Daytona](https://www.daytona.io/) sandbox (Python 3.9.17, 1 CPU, 2 GB), launched as Harbor 0.28.0 launches its built-in mini-swe-agent (same install, command line, environment variables; network open while installing, only the model endpoint while working; 900 s limit).
- `tool/sanitize.py --agent-files`: an answer file is a whole Python file, not a reply, so it is kept whole (the agent's own imports and helper functions stay), with the prompt's preamble (imports, helper functions) in front, as `sanitize_folder` puts it. `from __future__` imports go first.
- `tool/harbor_parity_data.py`: EvoEval_difficult with the fix of `EvoEval/23` and without `EvoEval/32` and `EvoEval/73`, whose references the authors confirmed as wrong in issue #2 (98 items).
- `tool/run_harbor_parity.sh`, `requirements-harbor-parity-{gen,eval}.txt`: one parity run and its two environments.

Sandbox image of the agent (`codegen/harbor_agent.Dockerfile`, the same file as the Harbor task's `environment/Dockerfile`):

```dockerfile
FROM python:3.9.17-slim-bookworm@sha256:42a5da33675ec5a692e8cdbb09ffa4e39588c10dd9a96235e543c498484ee18e
WORKDIR /workspace
```

Files of upstream EvoEval that the branch changes: `codegen/model.py` (the new decoder; optional local-model imports), `tool/sanitize.py` (the new `--agent-files` mode; `sanitize_folder` is unchanged) and this README. The evaluator (`evoeval/`) is unchanged.

Agent settings, the same on both parity sides: mini-swe-agent 2.4.6 with its built-in `mini` config, `--cost-limit 0`, LiteLLM timeout 3600 s, `max_tokens` 32768 (the gateway's default output limit of 8,192 tokens cut some replies of the model), no temperature set (the agent's default); 900 s per item. `--greedy --temperature 0` of `generate.py` apply to model decoders and are not passed to the agent. Model: requested as `deepseek-v4.1-flash` (LiteLLM `openai/deepseek-v4.1-flash`); the gateway served `deepseek-v4-1-flash-261017`.

Reproduce one original-side run:

```bash
git clone -b harbor-parity-v2 https://github.com/MrLYG/evoeval.git && cd evoeval && git checkout 9fc7852
uv venv --python 3.12 .venv-gen && VIRTUAL_ENV=.venv-gen uv pip install -r requirements-harbor-parity-gen.txt
uv venv --python 3.9 .venv-eval && VIRTUAL_ENV=.venv-eval uv pip install -r requirements-harbor-parity-eval.txt
export GEN_PYTHON=$PWD/.venv-gen/bin/python EVAL_PYTHON=$PWD/.venv-eval/bin/python
export DAYTONA_API_KEY=... OPENAI_API_KEY=... OPENAI_BASE_URL=...   # model endpoint of the agent
export HARBOR_PARITY_AGENT_MODEL=openai/deepseek-v4.1-flash
tool/run_harbor_parity.sh runs/run1 30      # 30 sandboxes at a time
```

The last line of `runs/run1/evaluate.log` is the pass@1 of the run. The Harbor side (Harbor 0.28.0) runs the same agent on the adapter's tasks:

```bash
harbor run -p datasets/evoeval-autoadapter -a mini-swe-agent -m openai/deepseek-v4.1-flash --ak version=2.4.6 --ak max_tokens=32768 -e daytona
```

Results of the parity runs (code of commit `9fc7852`; all 98 items, 5 runs per side, pass@1 in %):

| Side | Runs | Mean ± SEM |
|---|---|---|
| Original (this branch) | 67.35, 66.33, 66.33, 63.27, 65.31 | 65.72 ± 0.69 |
| Harbor (`evoeval-autoadapter`) | 67.35, 65.31, 67.35, 66.33, 65.31 | 66.33 ± 0.46 |

The ranges overlap. Records of every run (answer files, agent logs, `eval_results.json`, Harbor jobs): [kendx/parity-experiments#8](https://huggingface.co/datasets/kendx/parity-experiments/discussions/8), folder `adapters/evoeval-autoadapter/`. Adapter: [harbor-index/adapter-automation#36](https://github.com/harbor-index/adapter-automation/pull/36). All changes of this branch against EvoEval: [`d5ca310...harbor-parity-v2`](https://github.com/MrLYG/evoeval/compare/d5ca310...harbor-parity-v2).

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



