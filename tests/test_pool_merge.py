import pytest

from studies.pool02 import build_pool, load_full_pool, write_pool
from studies.probs02 import sizes


def tiny(tmp_path, n_templates=10, n_para=4):
    templates = build_pool(n=n_templates)
    write_pool(templates, tmp_path / "pool.jsonl.gz")
    para = [{**t, "id": f"p{t['id'][1:]}", "source": "paraphrase", "parent": t["id"]} for t in templates[:n_para]]
    para.append(dict(para[0]))  # a duplicate id must be dropped
    write_pool(para, tmp_path / "pool_paraphrased.jsonl.gz")
    return templates, para


def test_merge_includes_paraphrases_once(tmp_path):
    tiny(tmp_path)
    pool = load_full_pool(tmp_path)
    assert len(pool) == 14 and len({r["id"] for r in pool}) == 14
    assert sum(r["source"] == "paraphrase" for r in pool) == 4


def test_full_run_requires_the_paraphrase_file(tmp_path):
    write_pool(build_pool(n=5), tmp_path / "pool.jsonl.gz")
    assert len(load_full_pool(tmp_path)) == 5
    with pytest.raises(FileNotFoundError, match="paraphrase"):
        load_full_pool(tmp_path, require_paraphrases=True)


def test_sizes_fail_loudly_when_pool_is_too_small():
    assert sizes("full", 20_000) == (500, (2_000, 5_000, 19_500))
    assert sizes("full", 19_985) == (500, (2_000, 5_000, 19_485))  # a few refused paraphrases (prereg Deviation 2)
    with pytest.raises(ValueError, match="pre-registered"):
        sizes("full", 18_000)  # the unmerged pool: would have dropped the largest n silently
    with pytest.raises(ValueError, match="pre-registered"):
        sizes("full", 19_499)  # more than 500 prompts missing
    assert sizes("pilot", 500)[0] == 100  # small tables are still scaled down
