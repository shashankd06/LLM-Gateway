import pytest

from benchmarks.run import MODEL, MODES, SEEDS, correct, summarize, workload


def test_workload_and_scoring() -> None:
    first, second = (workload(s) for s in SEEDS[:2])
    assert first != second and sorted(first) == sorted(second)
    assert len(first) == 48 and len(set(first)) == 32
    assert correct("  paris.\n", "Paris")
    assert not correct("It is Paris", "Paris")
    assert not correct("12", "2")


def test_summary_checks_integrity() -> None:
    rows = [
        dict(
            request_id=f"{mode}-{s}-{i}",
            mode=mode,
            seed=s,
            index=i,
            question=q,
            answer=a,
            output=a,
            ms=i + 1,
            attempts=1,
            model=MODEL,
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            status="BYPASS" if mode == "off" else "MISS",
        )
        for mode in MODES
        for s in SEEDS
        for i, (q, a) in enumerate(workload(s))
    ]
    rows[-1].update(
        status="HIT",
        attempts=0,
        total_tokens=0,
        prompt_tokens=0,
        completion_tokens=0,
        output="wrong",
    )
    result = summarize(rows)[MODES[-1]]
    assert result["median_ms"] == 24.5 and result["p95_ms"] == 46
    assert result["incorrect_hits"] == result["hits"] == 1
    assert result["correct"] == result["provider_attempts"] == 191
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows + rows[:1])
    rows[-1]["status"] = "BYPASS"
    with pytest.raises(ValueError):
        summarize(rows)
