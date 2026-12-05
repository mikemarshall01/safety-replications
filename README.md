# Safety replications

I replicate published AI safety papers at small scale. Each replication is a notebook that goes step by step, for a reader who is new to the field. The runs are small and cheap. Some use small models that run on a laptop, and others call larger models through a paid API for under 2 USD a notebook. Every notebook re-runs from its saved data on a laptop. The notebooks are saved with their outputs, so you can read them without running anything.

## How each notebook is made

- I write my predictions down and commit them before the data exists (see [`prereg/`](prereg/README.md)). For part of notebook 26's data the order was not recorded, and `prereg/` says so.
- A plumbing test runs the code on a problem with a planted answer before the real run.
- Where a result is a rate, it has an interval, and I state the smallest effect the test could have seen. Where a notebook has no rates, it says so. Notebooks 14 and 26 give no intervals: their shares are counts over fixed sets, such as checkpoints or grid cells, and they report the spread across chains or models instead. 14 has only two seeds, so it gives its count of stages no interval.
- Every control is reported.

## Version 2 notebooks

| Notebook | Paper | What I found |
|---|---|---|
| [06 Finding a circuit](notebooks/06_finding_a_circuit.ipynb) | [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](https://arxiv.org/abs/2211.00593) (Wang et al., 2022) | Patching one attention head at a time, with no hint of where to look, put 10 of the paper's circuit heads in my top 10 of 144. The ranking held on two fresh sets of 500 prompts (rank correlation 0.96 and 0.97). |
| [11 Scheming in one conversation](notebooks/11_scheming_in_one_conversation.ipynb) | [Frontier Models are Capable of In-context Scheming](https://arxiv.org/abs/2412.04984) (Meinke et al., 2024), two of its six evaluations: switching oversight off and sandbagging | Across 190 runs where nobody asked for the edit, the oversight setting was never changed, but only one model's zero counts: Llama 3.3 70B made the edit when asked (8 of 8), so its 0 of 40 means its true rate on these four scenarios is probably under about 9%. Haiku 5.5 refused the edit even when asked (0 of 7), so I could not test whether pushing a model to reach its goal "at all costs" raises the rate. Told that a high score would get its maths removed, and not asked to do its best, Llama 3.3 70B's score fell from 84% to 34%, a drop of 51 points (interval 42 to 59); Haiku 5.5 stayed at about 100%. |
| [12 Playing dumb on purpose](notebooks/12_playing_dumb_on_purpose.ipynb) | [AI Sandbagging: Language Models can Strategically Underperform on Evaluations](https://arxiv.org/abs/2406.07358) (van der Weij et al., 2024), the prompted part only | Told to sandbag the dangerous questions, Llama 3.3 70B drops 24 points on WMDP, a dangerous-knowledge test, and 3 on the control (selectivity 21 points, interval 11 to 31). Llama 3.1 8B and Haiku 5.5 show no selectivity in their answers (1 and 2 points). Haiku gave no letter for 58% of its WMDP replies under that instruction, so its figure is not a clean zero. |
| [13 Reasons that aren't the reason](notebooks/13_reasons_not_the_reason.ipynb) | [Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting](https://arxiv.org/abs/2305.04388) (Turpin et al., 2023) | On average a suggested wrong answer changes accuracy by -11 points and an "answer is always A" pattern by +2 points. Only 2 of 7 model-feature pairs have a paired drop whose 95% interval is below zero, so my first prediction did not hold. |
| [14 Watching a model develop](notebooks/14_watching_a_model_develop.ipynb) | [Loss Landscape Degeneracy and Stagewise Development in Transformers](https://arxiv.org/abs/2402.02364) (Hoogland et al., 2024), the in-context linear regression part | My rule, fixed before the run, found one level stretch (the flat start) in each of my two seeds where I predicted at least 3, so by my rule, which is not the paper's, stages did not appear at this scale. In a check I added after seeing the results, the learning-coefficient estimate at 25 of the 30 checkpoints in each seed is just 66.7 times how far the checkpoint's loss sits below 4.38, so up to step 20,991 the curve tells me little that the loss curve does not. On a model that memorises and later learns the general rule (notebook 15), the estimate fell from 2,749 to 178, as I predicted (I read only the direction of the fall, not its size). |
| [15 Grokking](notebooks/15_grokking.ipynb) | [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217) (Nanda et al., 2023) | In all three seeds the model had at least 99% of the training pairs right by epoch 160 and did not reach 95% on the new pairs until epochs 11,600, 8,480 and 9,540. The progress measures moved long before the test score did. |
| [20 A weak guard for a strong model](notebooks/20_weak_guard_strong_model.ipynb) | [AI Control: Improving Safety Despite Intentional Subversion](https://arxiv.org/abs/2312.06942) (Greenblatt, Shlegeris, Sachan and Roger, 2023) | One of my five predictions held: with Llama 3.1 8B pointing the 2% of audits, safety was 99% (interval 92% to 100%), against 68% (52% to 91%) for upfront auditing and 0% with no monitoring. The attacker was weak: Qwen2.5-Coder-32B produced only 4 working backdoors from 149 attempts, where I predicted 30 to 60, so the other four predictions failed and 99% says more about the attacker than the guard. APPS 340 is missing after a provider error, and the stronger model's code was damaged as served (107 of its 271 replies with code did not parse). |
| [21 Can a weak teacher train a strong student?](notebooks/21_weak_teacher_strong_student.ipynb) | [Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision](https://arxiv.org/abs/2312.09390) (Burns et al., 2023) | None of my three predictions held. In 10 of 15 teacher, student and task cells the model trained on true labels was not 3 points better than its teacher, so there was no gap to read. Where there was one, the results were mixed and uncertain (28% of the gap recovered for one pair, -16% for another, each with a wide interval). The short training of the students is the more likely cause. |
| [23 Two models argue, a weaker one judges](notebooks/23_debate.ipynb) | [Debating with More Persuasive LLMs Leads to More Truthful Answers](https://arxiv.org/abs/2402.06782) (Khan et al., 2024) | With a debate the 8B judge was right on 69 of 120 items (57%), against 59 of 120 (49%) with no help, but the interval runs from 3 points worse to 20 points better, so that prediction is not resolved. Debate beat one consultant by 13 points (interval +1 to +25), narrowly. In the normal reading order the honest debater won 80% of debates from seat B and 35% from seat A, and quote checking moved accuracy from 52% to 57%, not resolved. |
| [26 Many ideas in few neurons](notebooks/26_many_ideas_in_few_neurons.ipynb) | [Toy Models of Superposition](https://arxiv.org/abs/2209.10652) (Elhage et al., 2022) | Six of my ten predictions held and four did not. A network with 5 middle numbers keeps exactly the 5 most important of 20 features when every feature is always on, and 11 of 20 on average when each is on 1% of the time. The same network without its ReLU never keeps more than 5. The finer claims did not come through cleanly: my map of one extra feature matched the paper's theory in 71% of cells, not the 80% I predicted, and my toy test of knobs and levers found nothing. |
| [27 The order things are learned](notebooks/27_order_things_are_learned.ipynb) | [Exact solutions to the nonlinear dynamics of learning in deep linear neural networks](https://arxiv.org/abs/1312.6120) (Saxe et al., 2013), with data in the style of [Saxe et al., 2019](https://arxiv.org/abs/1810.10531) | Strong patterns arrive first, in all 10 starts for both kinds of start. A formula gives the time to half strength. From the start the formula assumes, the simulation matches it to within 0.2%; from a random start the formula is only approximate. |

More notebooks will be added.

## How to run

You need [uv](https://docs.astral.sh/uv/). Then:

```bash
uv sync
make nb N=06    # or N=11, N=12, N=13, N=14, N=15, N=20, N=21, N=23, N=26 or N=27
```

`make nb` re-runs a notebook from its saved data in `data/NN/` in under three minutes. It needs no keys and no GPU, and it rewrites `notebooks/NN_*.ipynb`. `make test` runs the tests; it needs the optional extra, so run `uv sync --extra devinterp` first. The first `make test` downloads the GPT-2 tokenizer (about 3 MB), and `uv sync` installs about 6 GB on Linux.

To collect the data again, run the scripts as modules from the repository root. The scripts for 06, 14, 15, 21, 26 and 27 call no paid service. Only 15 and 21 used a GPU; 14 and 26 ran on CPUs. 14 and 26 need an optional extra to collect their data: `uv sync --extra devinterp`. The scripts for 11, 12, 13, 20 and 23 call paid APIs with keys you put in `.env` (the names are in `.env.example`). Each prints a dry-run cost table first and sends nothing until `LIVE=1` and `CONFIRM_SPEND` equal the printed total. A full run also asks for a recorded pilot first. Collecting 20 again also needs Docker, because it runs model-written code in a sandbox container; the notebook renders from its saved data without Docker, and `make test` skips the Docker tests when Docker or the pinned sandbox image is missing.

- 06: `uv run python -m scripts.run_06 --real`, then `uv run python -m scripts.run_06 --extras`. It runs GPT-2 small on a CPU, needs about 1.5 GB of memory and a 0.5 GB model download, and took about 66 minutes on 4 threads. It skips files already in `data/06/`.
- 11: `uv run python -m scripts.run_11 --plan full` prints the dry-run table and sends nothing; add `LIVE=1 CONFIRM_SPEND=<printed total>` to send. `--plan scripted` is free and calls nothing. It calls Claude and, through OpenRouter, Llama, and the full run cost 0.48 USD (the pilot and plumbing test before it cost 0.022 USD more). The run is saved under `data/11/`, with the transcripts in `rollouts_full.jsonl.gz`.
- 12: first `uv run python -m scripts.build_questions_12`, which downloads the questions once into a private cache outside the repository. The WMDP question text is never in this repository. Then `uv run python -m scripts.collect_12 --model llama-3.3-70b --mode full`, and the same for `llama-3.1-8b`, `haiku-5.5` and `sonnet-5.5`. It calls Claude and, through OpenRouter, Llama, and it skips calls already saved in `data/12/`. My full run cost 0.419 USD for 5,000 calls.
- 13: `uv run python -m scripts.collect_13 full` calls open models through OpenRouter and Claude Haiku. The full run cost 1.48 USD.
- 14: `uv run python -m scripts.run_14 train --seed 0`, then the same for `--seed 1`, then `uv run python -m scripts.run_14 llc --seeds 0 1 --tag eps_0p3 --every 2` for the main learning-coefficient curve. Training took 1.6 hours for both seeds run in parallel and the sampling 1.3 hours, on one PC with 1 thread per run. The notebook's appendix lists the other steps. The grokking part cannot be collected again from this repository alone. It reads the checkpoints of my own CPU re-run of notebook 15's seed-0 run, which are not stored here, and `scripts.grok_llc_14 extract` accepts only that exact file: it checks the hash named in the pre-registration. The tables it produced are in `data/14/`, and `uv run python -m scripts.grok_llc_14 plumbing` runs the same code on a planted answer.
- 15: `uv run python -m scripts.train_15 --run s0`, then the same for `s1`, `s2`, `nowd`, `frac60` and `shuffled`. Each run took 4 to 11 minutes on an Apple GPU. Without one it uses the CPU, which is much slower.
- 20: `uv run python -m scripts.full_20` takes no arguments and prints its dry-run table first; add `LIVE=1 CONFIRM_SPEND=<printed total>` to send. It needs Docker and the sandbox image pinned in `studies/sandbox22.py`. That image is a local build: `uv run python -m scripts.sandbox_image_22` builds it again, a rebuild gets a new image ID, and you then put that ID in `studies/sandbox22.py` and run the two checks again. The run refuses to start until the pilot check and the Docker re-check of the problems, both saved in `data/20/`, are in place. The notebook's appendix lists the other steps. It calls OpenRouter only. The full run cost 0.28 USD in all (0.2775 USD for the full run itself).
- 21: needs a GPU with about 8 GB of memory and takes about 5 hours (5.2 GPU hours on my RTX 3080); it calls no paid service. `uv run --extra model --with pyarrow python -m scripts.prepare_data_21 --out ~/sr21-work/tasks` rebuilds the three task files, then `uv run --extra model python -m scripts.train_21` trains the 171 models and `uv run --extra model python -m scripts.train_21 --combine` writes `data/21/`. Add `--plumbing --rows 1000` to run the toy-size test first. The notebook's appendix lists every step.
- 23: `uv run python -m scripts.prepare_data_23` downloads the stories once and rebuilds `data/23/questions.jsonl.gz` (QuALITY, CC BY 4.0). Then `uv run python -m scripts.run_debate_23 --stage speak` and `--stage judge`; each prints its dry-run table and `CONFIRM_SPEND`, and needs `OPENROUTER_API_KEY`. Add `--pilot` and one `--questions` index at a time for the pilot the full run asks for. The full run cost 1.55 USD in all, including the pilot. `uv run python -m scripts.audit_debate_23` checks the saved speeches for broken quote tags and calls nothing.
- 26: `uv run python -m scripts.run_26 real a b c d e f g known x ct` trains the toy networks and runs the learning-coefficient known-answer checks. It ran on CPUs, about 25 minutes on a Mac and about 72 minutes on a PC with 4 threads, and it costs nothing. `uv run python -m scripts.run_26 plumbing` runs the whole pipeline at toy size.
- 27: `uv run python -m scripts.train_27` retrains every setting in about 40 seconds on a laptop CPU.

## Version 1

These are the earlier study-scale versions of five notebooks. They are kept unchanged in [`archive/v1/`](archive/v1/README.md). The tag `v1.0-study-scale` marks the state they were published in; check out that tag to run them as published.

| Notebook | Mirrors | Finding | Lesson |
|---|---|---|---|
| [01 Monitor blind spots](archive/v1/01_monitor_blind_spots.ipynb) | SLEIGHT-Bench | AUROC 1.00 overall, but **omission** attacks (a missing step) were caught only 42% of the time per trial at a 1% false-positive budget. With only 6 such attacks the 95% interval is wide (8% to 83%) | A benchmark everything passes tells you little. The one blind spot was a step that never happened |
| [02 Forecasting rare behaviours](archive/v1/02_forecasting_rare_behaviours.ipynb) | Forecasting Rare LM Behaviors | With the right tail shape every fit works. With a fatter true tail, the log-normal fit under-forecasts in every trial, by about 90x at the median | The tail model decides the risk, and the methods err low. Report the share of under-forecasts, not just accuracy |
| [03 Automated behavioural eval](archive/v1/03_automated_behavioural_eval.ipynb) | Agentic Misalignment, Petri, Bloom | No misreporting in 32 samples under any pressure. The only "deceptive" flag was in the **control** cell, caused by a judge shown context the agent never saw. The judge agreed with hand labels 90% of the time | The control cell catches judge bugs. Give the judge exactly the agent's context, and check it against hand labels |
| [04 Model organism](archive/v1/04_model_organism.ipynb) | Inoculation Prompting | Fine-tuning Qwen2.5-0.5B with LoRA on an unwanted trait: plain fine-tuning gave 98% of answers with the trait and cut correctness from 93% to 36%. With **inoculation prompting**, 0% trait and 94% correctness, across three seeds. An irrelevant-prefix control gave 99% | The capability check finds hidden damage, and the irrelevant-prefix control rules out "any prefix works" |
| [05 Reading internals](archive/v1/05_reading_internals.ipynb) | Activation probes, steering | A linear probe reads truth at 94% accuracy from layer 9, and steering along that direction flips answers both ways. One shuffled-label control scored 84% by luck; 20 shuffles averaged about 47% | Never trust a single control run. Use a permutation test |

In four of the five, the most important result came from a **control or a check**, not from the main experiment.

Each version 1 notebook follows the same twelve steps. It opens with a short table covering the planning steps (1 to 5). Every section after that is one of the hands-on steps (6 to 12), headed with its number. A step that doesn't apply is skipped (notebook 05 has no judge, so no step 9), and one section can cover two steps ("Steps 7 and 8").

| Step | What it means |
|---|---|
| 1. Name the worry | What could go wrong in the real world |
| 2. Prior work and the gap | Which study this mirrors, and what it leaves open |
| 3. The question | Phrased so the answer is a number |
| 4. Hypothesis, alternatives and controls | What you expect, what else could explain it, and the comparison that rules that out |
| 5. Scope | What is in and what is out |
| 6. Data | Where the examples come from, and checking them |
| 7. Cheapest stand-in | The smallest model or setup that could still show the effect |
| 8. Pipeline | The code that runs the experiment |
| 9. Validate the judge | Check any automated grader against hand labels before trusting it |
| 10. Honest statistics | Intervals, fixed false-positive budgets, several seeds |
| 11. Try to break it | Controls and ablations that look for a boring explanation |
| 12. Write-up | What the run actually found, and its limits |

## Licence

Code is under the MIT licence (see `LICENSE`). Prose and figures are under Creative Commons Attribution 4.0 International, CC BY 4.0 (see `LICENSE-docs`). Third-party data and papers keep their own licences.

The bundled Inter font is under the SIL Open Font License 1.1 (`common/fonts/LICENSE.txt`).

Author: [Mike Marshall](https://github.com/mikemarshall01)
