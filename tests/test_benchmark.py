import runpy
from pathlib import Path

import pytest

from memorbit import Memory

bench = runpy.run_path(str(Path(__file__).parent.parent / "benchmarks" / "longmemeval.py"))


def test_metrics_reward_finding_everything_early():
    perfect = bench["metrics"](["a", "b", "c"], {"a", "b"})
    assert perfect["any@1"] == 1 and perfect["all@1"] == 0 and perfect["all@5"] == 1
    assert perfect["ndcg@10"] == 1
    late = bench["metrics"](["x", "a"], {"a"})
    assert late["any@1"] == 0 and late["any@5"] == 1
    assert late["ndcg@10"] == pytest.approx(0.6309, abs=1e-4)
    assert set(bench["metrics"]([], {"a"}).values()) == {0}


def test_one_question_is_scored_by_session_and_by_message():
    question = {
        "question_id": "q1",
        "question_type": "single-session-user",
        "question": "What is my dog called?",
        "answer_session_ids": ["s2"],
        "haystack_session_ids": ["s1", "s2"],
        "haystack_sessions": [
            [{"role": "user", "content": "I like green tea"}],
            [
                {"role": "user", "content": "My dog is called Rex", "has_answer": True},
                {"role": "assistant", "content": "Lovely name for a dog"},
                {"role": "user", "content": " "},
            ],
        ],
    }
    result = bench["run"]([question], Memory)
    assert result["session"] == {"questions": 1, **dict.fromkeys(bench["metrics"]([], {"a"}), 1)}
    assert result["message"]["any@1"] == 1
    assert result["session_by_type"]["single-session-user"]["questions"] == 1
