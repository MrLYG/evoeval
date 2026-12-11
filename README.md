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



## Harbor parity: mini-swe-agent as one more model

This branch (`harbor-parity-v2`) adds one model to EvoEval, so that EvoEval itself can run the agent used for the parity experiment of the Harbor adapter `evoeval-autoadapter` (EvoEval_difficult). Everything else is EvoEval at commit `d5ca310`.

**What changed against upstream `d5ca310`** (`git diff d5ca310..harbor-parity-v2`):

| File | Change | Affects scores? |
|---|---|---|
| `codegen/model.py` | New class `MiniSweAgentDecoder` and its `make_model` entry `mini-swe-agent`. For each problem it builds the prompt of EvoEval's API chat models (`Please complete the following code snippet.` + the problem in a code block), adds one line (`Write the completed code snippet to \`solution.py\` in the current directory.`), runs `mini-swe-agent` as a subprocess in a new empty folder, and returns that file. The file is the complete solution, which `evoeval.evaluate` reads; `tool/sanitize.py` is not used. Each problem runs as a new user of its own (umask 077); afterwards the user's processes are killed and its files removed, so agents that run at the same time, or later, cannot see each other's work. | No change to scoring. |
| `harbor_parity/setup_machine.sh` | Prepares one machine from EvoEval's evaluation image: Debian archive sources; the packages that `codegen/model.py` imports, pinned to versions of March 2024; the user `agent` with mini-swe-agent 2.4.6; removes the installed `evoeval`/`evalplus` packages and the image's repository copy from the system (the original then runs from this repository and a root-only copy of evalplus 0.2.0), so that agents cannot see EvoEval's code or name; downloads EvoEval's data into root's home. | No. |
| `harbor_parity/run_original.sh` | Runs `codegen/generate.py --model mini-swe-agent --greedy` in N workers (`--id-range`), reading the problems under the neutral name `problems`, then `python3 -m evoeval.evaluate --dataset EvoEval_difficult --parallel 1`. Refuses an existing output folder and stops if a worker fails. | No. |
| `harbor_parity/make_parity_data.py` | Writes the problem list of a run (the 96-problem parity set, or given IDs) as an `EVOEVAL_OVERRIDE_PATH` folder, with records copied unchanged. | No. |

Scoring code (`evoeval/`), data and the prompts of the other models are unchanged.

**Agent settings** (same as the Harbor side): `mini-swe-agent==2.4.6` installed with `uv tool install --python 3.12 mini-swe-agent==2.4.6 --with "litellm[mcp]" --with orjson --with fastapi`; model `openai/deepseek-v4.1-flash` through an OpenAI-compatible endpoint (`OPENAI_BASE_URL`, `OPENAI_API_KEY`); command `mini-swe-agent --yolo --model=<model> --task=<prompt> --output=<trajectory> --cost-limit 0 -c mini -c model.model_kwargs.timeout=3600 -c model.model_kwargs.extra_headers.X-Session-ID=<id> -c model.model_kwargs.api_base=<OPENAI_BASE_URL> --exit-immediately` with `MSWEA_CONFIGURED=true` and `MSWEA_COST_TRACKING=ignore_errors`; time limit 1800 s per problem; a new empty folder per problem; during generation the machine reaches only the model endpoint (no other internet).

**Reproduce** (one machine, e.g. a cloud sandbox with 32 CPUs and 48 GB, from EvoEval's evaluation image `evoeval/evoeval@sha256:47479ef7f0cc830659c99cae75cd03ba898773ca4643d54f27995bbd8d25dc7c`, this repository at `/root/orig`, as root):

```bash
cd /root/orig
bash harbor_parity/setup_machine.sh
PYTHONPATH=/root/orig:/root/pylib python3 harbor_parity/make_parity_data.py /root/parity_data   # 96 problems
# Restrict the machine's network to the model endpoint's host, then:
export OPENAI_API_KEY=... OPENAI_BASE_URL=... AGENT_USER=agent \
       MINI_SWE_AGENT_MODEL=openai/deepseek-v4.1-flash AGENT_TIMEOUT_SEC=1800
for k in 1 2 3 4 5; do
    EVOEVAL_OVERRIDE_PATH=/root/parity_data bash harbor_parity/run_original.sh /root/runs/run$k EvoEval_difficult 16
done
```

Each run prints EvoEval's pass@1 and writes `/root/runs/run$k/problems/mini-swe-agent_temp_0.0/eval_results.json`. (The reported runs 2–5 ran two at a time.)

**Parity results** (EvoEval_difficult, the 96-problem parity set, mini-swe-agent 2.4.6 + deepseek-v4.1-flash, served `deepseek-v4-1-flash-261017`; pass@1 in %, 5 runs per side):

| Side | Runs | Mean ± SEM |
|---|---|---|
| This fork (EvoEval's own generation and evaluation) | 71.88, 64.58, 67.71, 64.58, 66.67 | 67.08 ± 1.34 |
| Harbor adapter `evoeval-autoadapter` | 63.54, 66.67, 65.62, 65.62, 65.62 | 65.41 ± 0.51 |

The run ranges overlap. Run 1 used 16 workers here and 32 trials on Harbor; runs 2–5 used 16 per run on each side, two runs at a time.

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



