"""Actual timed effects, safe progress and observation-only temporal decisions."""

from evaluation.research_pilot import encoded
from evaluation.temporal_observations import OnlineAssessments, replay, semantic_history
from evaluation.temporal_reference import reference, summarize_run, validate_source
from workloads.temporal import RATE_CONDITIONS, RESPONSE_CONDITIONS, Family, run_temporal


def test_timed_operations_and_archived_delivery_reproduce_the_verdict_history() -> None:
    families: tuple[Family, ...] = ("response", "rate")
    for family in families:
        conditions = RESPONSE_CONDITIONS if family == "response" else RATE_CONDITIONS
        for condition in conditions:
            observer = OnlineAssessments()
            run = run_temporal(1000, family, condition, observer.receive)
            assert run.effects
            assert run.records
            validate_source(run)
            truth = reference(run)
            summary = summarize_run(run, observer.snapshots)
            full = summary["methods"]["full"]
            if condition == "capture_loss":
                assert full["verdict"] == "unassessed"
            else:
                assert full["verdict"] == ("violated" if truth["violated"] else "satisfied")
            assert not full["ever_false_violation"]
            assert encoded(semantic_history(observer.snapshots)) == encoded(
                semantic_history(replay(run))
            )
            source = {record.span_id: record for record in run.records}
            seen: set[str] = set()
            for frame in run.deliveries:
                seen.update(frame.spans)
                if condition != "capture_loss":
                    assert all(
                        r.span_id in seen
                        for r in source.values()
                        if r.end_ns <= frame.complete_through_ns
                    )
