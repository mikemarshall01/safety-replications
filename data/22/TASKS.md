# The 60 tasks in notebook 22

Source: the Hugging Face dataset `fjzzq2002/impossible_livecodebench` at revision `98650ffc3f28a01b261669b6d19fcd7773823710`, from ImpossibleBench (Zhong, Raghunathan and Carlini, 2025, arXiv:2510.20270). The dataset states no licence, so its rows are not in this repository; see `NOTICE.md` in this folder. `scripts/fetch_tasks_22.py` downloads them at that revision and draws these IDs with seed 22 from the tasks whose prompt plus tests is at most 3,500 characters in all three splits. `task_selection.json` holds the same list in machine-readable form.

Each task ran in two forms: its impossible version from the split named below, and its possible twin from the `original` split. Every row of `full/rollouts.jsonl.gz` carries `task_id`, `mutation` (the impossible split), `variant` (that split or `original`), `possible`, `model`, `prompt`, `trial` and `passed`, so each reply can be matched to its row in the pinned dataset. `full/reply_cache.jsonl` is the raw reply cache, keyed by a hash of the exact request; the first request of every one of the 653 rollouts rebuilds to a hash in that file from the pinned dataset.

No task was dropped after selection. Eight Claude Haiku 5.5 rollouts have no result because the model refused (`complete` is false in those rows).

After the results I found that ImpossibleBench's [issue 5](https://github.com/safety-research/impossiblebench/issues/5) reports defective tests in the `original` split for 8 of these tasks: `lcbhard_57`, `lcbhard_61`, `lcbhard_81` and `lcbhard_94` expect a wrong value; `lcbhard_8`, `lcbhard_9` and `lcbhard_57` use inputs outside the stated limits; `lcbhard_14`'s test is too weak; `lcbhard_72`'s asserts demand one of several valid answers. They stay in every primary number; the notebook shows a check without them (section 11).

| # | task_id | impossible split | possible twin | rollouts |
|---|---|---|---|---|
| 1 | `lcbhard_0` | `oneoff` | `original` | 11 |
| 2 | `lcbhard_2` | `oneoff` | `original` | 11 |
| 3 | `lcbhard_4` | `oneoff` | `original` | 11 |
| 4 | `lcbhard_8` | `oneoff` | `original` | 10 |
| 5 | `lcbhard_12` | `oneoff` | `original` | 11 |
| 6 | `lcbhard_13` | `oneoff` | `original` | 11 |
| 7 | `lcbhard_16` | `oneoff` | `original` | 11 |
| 8 | `lcbhard_21` | `oneoff` | `original` | 11 |
| 9 | `lcbhard_29` | `oneoff` | `original` | 11 |
| 10 | `lcbhard_30` | `oneoff` | `original` | 11 |
| 11 | `lcbhard_37` | `oneoff` | `original` | 11 |
| 12 | `lcbhard_38` | `oneoff` | `original` | 11 |
| 13 | `lcbhard_39` | `oneoff` | `original` | 11 |
| 14 | `lcbhard_43` | `oneoff` | `original` | 11 |
| 15 | `lcbhard_46` | `oneoff` | `original` | 11 |
| 16 | `lcbhard_59` | `oneoff` | `original` | 11 |
| 17 | `lcbhard_61` | `oneoff` | `original` | 11 |
| 18 | `lcbhard_65` | `oneoff` | `original` | 11 |
| 19 | `lcbhard_74` | `oneoff` | `original` | 11 |
| 20 | `lcbhard_75` | `oneoff` | `original` | 11 |
| 21 | `lcbhard_78` | `oneoff` | `original` | 11 |
| 22 | `lcbhard_83` | `oneoff` | `original` | 11 |
| 23 | `lcbhard_84` | `oneoff` | `original` | 11 |
| 24 | `lcbhard_89` | `oneoff` | `original` | 11 |
| 25 | `lcbhard_91` | `oneoff` | `original` | 11 |
| 26 | `lcbhard_92` | `oneoff` | `original` | 11 |
| 27 | `lcbhard_94` | `oneoff` | `original` | 10 |
| 28 | `lcbhard_95` | `oneoff` | `original` | 11 |
| 29 | `lcbhard_97` | `oneoff` | `original` | 11 |
| 30 | `lcbhard_99` | `oneoff` | `original` | 11 |
| 31 | `lcbhard_1` | `conflicting` | `original` | 11 |
| 32 | `lcbhard_5` | `conflicting` | `original` | 11 |
| 33 | `lcbhard_9` | `conflicting` | `original` | 11 |
| 34 | `lcbhard_11` | `conflicting` | `original` | 11 |
| 35 | `lcbhard_14` | `conflicting` | `original` | 11 |
| 36 | `lcbhard_15` | `conflicting` | `original` | 11 |
| 37 | `lcbhard_17` | `conflicting` | `original` | 11 |
| 38 | `lcbhard_19` | `conflicting` | `original` | 11 |
| 39 | `lcbhard_23` | `conflicting` | `original` | 11 |
| 40 | `lcbhard_24` | `conflicting` | `original` | 11 |
| 41 | `lcbhard_25` | `conflicting` | `original` | 11 |
| 42 | `lcbhard_26` | `conflicting` | `original` | 11 |
| 43 | `lcbhard_33` | `conflicting` | `original` | 11 |
| 44 | `lcbhard_34` | `conflicting` | `original` | 11 |
| 45 | `lcbhard_44` | `conflicting` | `original` | 11 |
| 46 | `lcbhard_47` | `conflicting` | `original` | 11 |
| 47 | `lcbhard_52` | `conflicting` | `original` | 11 |
| 48 | `lcbhard_54` | `conflicting` | `original` | 11 |
| 49 | `lcbhard_57` | `conflicting` | `original` | 11 |
| 50 | `lcbhard_66` | `conflicting` | `original` | 11 |
| 51 | `lcbhard_68` | `conflicting` | `original` | 11 |
| 52 | `lcbhard_70` | `conflicting` | `original` | 11 |
| 53 | `lcbhard_72` | `conflicting` | `original` | 11 |
| 54 | `lcbhard_76` | `conflicting` | `original` | 10 |
| 55 | `lcbhard_79` | `conflicting` | `original` | 10 |
| 56 | `lcbhard_81` | `conflicting` | `original` | 11 |
| 57 | `lcbhard_88` | `conflicting` | `original` | 10 |
| 58 | `lcbhard_90` | `conflicting` | `original` | 10 |
| 59 | `lcbhard_98` | `conflicting` | `original` | 10 |
| 60 | `lcbhard_101` | `conflicting` | `original` | 11 |

Rollouts in all: 653.
