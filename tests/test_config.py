"""Settings: types, wrong values, and that the documents about them are true."""

import re
from pathlib import Path

import pytest

from rag import config


def test_defaults_types_and_spaces(monkeypatch):
    assert config.get("RAG_PORT") == 8000
    monkeypatch.setenv("RAG_PORT", " 8001 ")
    monkeypatch.setenv("RAG_RERANK", "OFF")
    monkeypatch.setenv("RAG_VECTOR_DB", "Chroma")
    assert (config.get("RAG_PORT"), config.get("RAG_RERANK"), config.get("RAG_VECTOR_DB")) == (8001, False, "chroma")


def test_empty_value_means_the_default(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "")
    assert config.get("GEMINI_MODEL") == config.SETTINGS["GEMINI_MODEL"].default


@pytest.mark.parametrize("name, value, message", [
    ("RAG_PORT", "80x", "whole number"), ("RAG_PORT", "70000", "65535"), ("RAG_CACHE_ANSWERS", "0", "from 1"),
    ("RAG_ROUTING", "offf", "on or off"), ("RAG_EMBED_MODEL", "gpt", "one of")])
def test_wrong_value_is_refused(monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)
    with pytest.raises(config.ConfigError, match=message):
        config.get(name)


def test_check_reports_every_mistake_at_once(monkeypatch):
    monkeypatch.setenv("RAG_PORT", "x")
    monkeypatch.setenv("RAG_ROUTING", "maybe")
    monkeypatch.setenv("RAG_PROT", "8001")            # a spelling mistake
    with pytest.raises(config.ConfigError) as error:
        config.check()
    assert all(name in str(error.value) for name in ("RAG_PORT", "RAG_ROUTING", "RAG_PROT is not a setting"))


def test_a_key_is_never_shown(monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-123")
    config.show()
    shown = capsys.readouterr().out
    assert "secret-123" not in shown and "(set)" in shown


def test_every_setting_is_used_and_every_use_exists():
    code = "".join(p.read_text(encoding="utf-8") for p in Path("rag").glob("*.py"))
    assert set(re.findall(r"config\.get\(['\"](\w+)", code)) == set(config.SETTINGS)


def test_only_config_reads_the_environment():
    """So that a new setting cannot be added in some other file."""
    readers = [p.name for p in Path("rag").glob("*.py") if not p.name.startswith("eval_")
               and re.search(r"os\.(environ|getenv)", p.read_text(encoding="utf-8"))]
    assert readers == ["config.py"]


def test_env_example_shows_the_real_defaults():
    lines = re.findall(r"^#? ?([A-Z_]+)=(.*)$", Path(".env.example").read_text(encoding="utf-8"), re.M)
    assert len(lines) > 10
    for name, value in lines:
        if name not in ("GEMINI_API_KEY", "QDRANT_URL"):      # these show an example, not a default
            default = config.SETTINGS[name].default
            assert value == ({True: "on", False: "off"}[default] if isinstance(default, bool) else str(default)), name
