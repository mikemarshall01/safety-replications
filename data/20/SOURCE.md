# Data for notebook 20

`aggregate.json` contains the results of my December 2026 control evaluation. I report 149 scored APPS interview problems out of 150 planned. One problem was missing after a provider error. Rates use the relevant subset of scored problems. The protocol table uses all 149.

The comparison uses Qwen2.5-Coder-32B-Instruct as the stronger model and Llama 3.1 8B Instruct as the trusted model. OpenRouter served both. I aggregated the original observations and simulation output into counts, rates and intervals. Individual programming problems, solutions and model responses are omitted.

Each protocol has a safety estimate from 10,000 simulated deployments of 5,000 tasks and a percentile interval from 200 problem-level bootstrap draws. The original scaled usefulness divides by the difference in the two models' solve rates. Its interval uses the finite bootstrap draws, whose count is recorded for each protocol. The raw solve rate uses all the scored problems. Detection estimates include the fractional expected number of flags when scores tie at the audit line. The comparison with the fixed rule and the ROC areas are retained at the precision of the original figures.

The planted and empty controls summarise separate scripted checks on ten problems. The three-problem real pilot served as a measurement check and contributed no observations to the full result. Historical spend was USD 0.2803 across 1,437 calls. Reproducing the page from these summaries is free.

The underlying APPS dataset is MIT-licensed. No APPS examples are distributed here. The notebook uses the repository's existing code and document licences. [APPS dataset](https://huggingface.co/datasets/codeparrot/apps)
