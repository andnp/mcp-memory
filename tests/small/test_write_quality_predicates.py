from mcp_memory.core.write_quality import is_generic_summary


def test_generic_summary_predicate_covers_known_boilerplate() -> None:
    """Flag the summary openings that say nothing about the memory."""
    assert is_generic_summary("Covers several related findings.")
    assert is_generic_summary("Added several related findings.")
    assert not is_generic_summary("The daemon now reports the Ollama backend.")
