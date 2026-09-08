"""Regression: sub-threshold replay maintenance must not summarize history."""

from unittest.mock import Mock

import pytest

import hermes_lcm.engine as lcm_engine
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.externalize import extract_externalized_ref, load_externalized_payload


@pytest.fixture
def engine(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        fresh_tail_count=2,
        leaf_chunk_tokens=1,
        context_threshold=0.75,
        large_output_externalization_enabled=True,
        large_output_externalization_threshold_chars=1_000_000,
        large_output_active_replay_stubbing_enabled=True,
        large_output_active_replay_stub_threshold_tokens=5,
    )
    instance = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    instance.on_session_start("threshold-policy", context_length=1_050_000)
    yield instance
    instance.shutdown()


@pytest.fixture
def messages():
    return [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Keep this old request verbatim."},
        {"role": "assistant", "content": "Keep this old answer verbatim."},
        {"role": "assistant", "content": "Reading", "tool_calls": [
            {"id": "read-call", "type": "function", "function": {
                "name": "read_file", "arguments": "{}",
            }},
        ]},
        {"role": "tool", "tool_call_id": "read-call", "content": "tool payload " * 100},
    ]


def test_below_threshold_cleanup_preserves_old_history_without_summary(engine, messages, monkeypatch):
    summary = Mock(side_effect=AssertionError("below-threshold maintenance summarized"))
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    assert engine.threshold_tokens == 787_500
    assert engine.should_compress(100_000) is False
    assert engine.should_compress_preflight(messages) is True

    result = engine.compress(messages, current_tokens=100_000)

    summary.assert_not_called()
    assert messages[1:3] == result[1:3]
    tool = next(m for m in result if m.get("role") == "tool")
    assert tool["content"].startswith("[Externalized tool output:")
    recovered = load_externalized_payload(
        extract_externalized_ref(tool["content"]),
        config=engine._config,
        hermes_home=engine._hermes_home,
    )
    assert recovered["content"] == messages[-1]["content"]
    assert engine._dag.get_session_node_count(engine._session_id) == 0
    assert engine.last_compression_status == "sanitized"


def test_noncleanup_replay_difference_does_not_request_early_summary(engine, messages, monkeypatch):
    from copy import deepcopy

    replay = deepcopy(messages)
    replay[1]["content"] += " Normalized whitespace."
    monkeypatch.setattr(engine, "_ingest_messages", lambda _: replay)
    assert engine._replay_diff_requests_ingest_cleanup(messages, replay) is False
    assert engine.should_compress_preflight(messages) is False


@pytest.mark.parametrize("mode", ["threshold", "manual", "focused", "overflow", "direct"])
def test_legitimate_compression_still_summarizes(engine, messages, monkeypatch, mode):
    summary = Mock(return_value=("A compact summary of the old exchange.", 1))
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    if mode == "overflow":
        # Isolate the existing overflow signal from provider/network behavior.
        monkeypatch.setattr(engine, "_should_force_overflow_recovery", lambda **_: True)
    if mode != "direct":
        assert engine.should_compress_preflight(messages) is True
    kwargs = {"current_tokens": engine.threshold_tokens if mode == "threshold" else 100_000}
    if mode == "manual":
        kwargs["force"] = True
    if mode == "focused":
        kwargs["focus_topic"] = "old exchange"

    engine.compress(messages, **kwargs)

    assert summary.called
    assert engine._dag.get_session_node_count(engine._session_id) > 0
    assert not engine._preflight_maintenance_requested


def test_cleanup_marker_does_not_leak_to_next_direct_compression(engine, messages, monkeypatch):
    summary = Mock(return_value=("A compact summary of the old exchange.", 1))
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    assert engine.should_compress_preflight(messages) is True
    result = engine.compress(messages, current_tokens=100_000)
    summary.assert_not_called()
    engine.compress(result, current_tokens=100_000)
    assert summary.called


@pytest.mark.parametrize("tokens", [None, 0, 787_499])
def test_cleanup_uses_safe_fallback_or_subthreshold_count(engine, messages, monkeypatch, tokens):
    summary = Mock(side_effect=AssertionError("below-threshold maintenance summarized"))
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    assert engine.should_compress_preflight(messages) is True
    engine.compress(messages, current_tokens=tokens)
    summary.assert_not_called()


@pytest.mark.parametrize("tokens", [None, 0, -1])
def test_nonpositive_count_falls_back_to_above_threshold_estimate(engine, messages, monkeypatch, tokens):
    import hermes_lcm.compaction as compaction

    summary = Mock(return_value=("A compact summary of the old exchange.", 1))
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    assert engine.should_compress_preflight(messages) is True
    monkeypatch.setattr(compaction, "count_messages_tokens", lambda _: engine.threshold_tokens)
    monkeypatch.setattr(engine, "_should_force_overflow_recovery", lambda **_: False)
    engine.compress(messages, current_tokens=tokens)
    assert summary.called


def test_preflight_marker_initialized_cleanly(engine):
    assert engine._preflight_maintenance_requested is False


def test_session_reset_clears_pending_preflight_marker(engine, messages, monkeypatch):
    summary = Mock(return_value=("A compact summary of the old exchange.", 1))
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    assert engine.should_compress_preflight(messages) is True
    engine.on_session_reset()
    assert engine._preflight_maintenance_requested is False
    engine.on_session_start("after-reset", context_length=1_050_000)
    engine.compress(messages, current_tokens=100_000)
    assert summary.called


def test_below_threshold_deferred_debt_does_not_request_repeated_maintenance(engine, messages):
    engine._config.deferred_maintenance_enabled = True
    engine._config.large_output_active_replay_stubbing_enabled = False
    assert engine._ingest_messages(messages) == messages
    engine._refresh_raw_backlog_debt(messages)
    assert engine._should_run_deferred_maintenance(messages) is True
    for _ in range(2):
        assert engine.should_compress_preflight(messages) is False
        assert engine._preflight_maintenance_requested is False
    assert engine._has_raw_backlog_debt() is True


def test_cleanup_does_not_condense_existing_summaries(engine, messages, monkeypatch):
    condensation = Mock(side_effect=AssertionError("maintenance condensed DAG"))
    monkeypatch.setattr(engine, "_maybe_condense", condensation)
    assert engine.should_compress_preflight(messages) is True
    engine.compress(messages, current_tokens=100_000)
    condensation.assert_not_called()
