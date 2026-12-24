"""Gemini is busy, slow or at a limit: retries, lost time, fallback, messages."""

from types import SimpleNamespace

import httpx
import pytest
from conftest import gemini_error
from google.genai import types

from rag import generator

BUSY = gemini_error(503)
TIMEOUT = httpx.ReadTimeout("no answer")
DAILY = gemini_error(429, "Quota GenerateRequestsPerDayPerProjectPerModel. Please retry in 5h1m", "RESOURCE_EXHAUSTED")


def minute(seconds):
    return gemini_error(429, f"Quota GenerateRequestsPerMinute. Please retry in {seconds}s", "RESOURCE_EXHAUSTED")


class Script:
    """A Gemini that follows a script of (seconds it takes, result or error); the last step repeats."""

    def __init__(self, monkeypatch, *steps):
        self.steps, self.requests, self.waits, self.now = list(steps), [], [], 0.0
        monkeypatch.setattr(generator, "time", SimpleNamespace(monotonic=lambda: self.now))
        monkeypatch.setattr(generator, "_sleep", self.sleep)
        self.models = generator.QuotaAwareModels(self)

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds

    def generate_content(self, **request):
        self.requests.append(request)
        seconds, result = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        self.now += seconds
        if isinstance(result, Exception):
            raise result
        return result

    def generate_content_stream(self, **request):
        yield from self.generate_content(**request)

    def ask(self):
        """The answer, or the error."""
        try:
            return self.models.generate_content(model="A", config=types.GenerateContentConfig(temperature=0.3))
        except Exception as e:
            return e


def test_busy_once_then_good(monkeypatch):
    g = Script(monkeypatch, (1, BUSY), (1, "yes"))
    assert g.ask() == "yes" and g.waits == [2]


@pytest.mark.parametrize("error", [BUSY, httpx.ConnectError("no internet")])
def test_three_tries_and_not_more(monkeypatch, error):
    g = Script(monkeypatch, (1, error))
    assert g.ask() is error and len(g.requests) == 3 and g.waits == [2, 4]


def test_a_wrong_request_is_not_tried_again(monkeypatch):
    g = Script(monkeypatch, (0, gemini_error(400, "bad", "INVALID_ARGUMENT")))
    g.ask()
    assert len(g.requests) == 1


def test_one_question_loses_about_60_seconds_at_most(monkeypatch):
    g = Script(monkeypatch, (30, TIMEOUT))
    with generator.time_limit():
        assert [g.ask(), g.ask(), g.ask()] == [TIMEOUT] * 3       # router, answer, ...
    assert g.now <= 62


def test_good_calls_cost_no_time(monkeypatch):
    g = Script(monkeypatch, (29, "part"))
    with generator.time_limit():
        assert [g.ask() for _ in range(10)] == ["part"] * 10      # a long document


def test_the_second_try_gets_the_time_that_is_left(monkeypatch):
    g = Script(monkeypatch, (30, TIMEOUT), (1, "yes"))
    with generator.time_limit():
        assert g.ask() == "yes"
    assert [r["config"].http_options.timeout for r in g.requests] == [30_000, 28_000]
    assert g.requests[1]["config"].temperature == 0.3             # the other options stay


def test_short_minute_limit_waits_and_long_one_tells_the_user(monkeypatch):
    g = Script(monkeypatch, (0, minute(20)), (1, "yes"))
    with generator.time_limit():
        assert g.ask() == "yes" and g.waits == [21]
    g = Script(monkeypatch, (0, minute(58)), (1, "yes"))
    with generator.time_limit():
        assert generator.is_rate_limit(g.ask()) and g.waits == []
    g = Script(monkeypatch, (0, minute(58)), (1, "yes"))          # an evaluation has no limit
    assert g.ask() == "yes" and g.waits == [59]


def test_daily_limit_changes_to_the_other_model(monkeypatch):
    g = Script(monkeypatch, (0, DAILY), (1, "B says"), (1, "B again"))
    monkeypatch.setattr(generator, "_fallback", "B")
    assert (g.ask(), g.ask()) == ("B says", "B again") and g.waits == []
    assert [r["model"] for r in g.requests] == ["A", "B", "B"]    # A is not asked again before its reset


def test_a_stream_is_tried_again_only_before_its_first_word(monkeypatch):
    g = Script(monkeypatch, (1, BUSY), (1, ["He", "llo"]))
    assert list(g.models.generate_content_stream(model="A")) == ["He", "llo"]

    def breaks():
        yield "He"
        raise BUSY
    g = Script(monkeypatch, (1, breaks()))
    with pytest.raises(type(BUSY)):
        list(g.models.generate_content_stream(model="A"))
    assert len(g.requests) == 1                                   # else the user reads "HeHello"


@pytest.mark.parametrize("error, status, words", [
    (minute(20), 429, "about a minute"), (DAILY, 429, "5 h 1 min"), (BUSY, 502, "busy"),
    (gemini_error(400, "API key not valid", "INVALID_ARGUMENT"), 500, "key"), (KeyError("x"), 502, "went wrong")])
def test_the_user_gets_plain_words(error, status, words):
    got_status, message = generator.user_message(error)
    assert got_status == status and words in message
    assert not any(bad in message for bad in ("RESOURCE", "Quota", "Error", "{"))


def test_a_test_without_the_fake_gemini_fails():
    """The safety net of conftest.py works."""
    with pytest.raises(AssertionError, match="calls Gemini"):
        generator.get_client().models.generate_content(model="A")
