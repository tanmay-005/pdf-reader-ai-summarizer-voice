"""Sign in with Google (Phase 8.4). The Google here is a fake one, but it signs with a real key."""

import base64
import hashlib
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from google.auth import crypt, jwt
from google.oauth2 import id_token
from test_users import ask, browser, guest, names, server, upload  # noqa: F401  (the fixtures)

from rag import api, chats, config, google_login, log, spaces, users

pytestmark = pytest.mark.models


def new_key():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                serialization.NoEncryption())
    public = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    return crypt.RSASigner.from_string(private, "key-1"), public.decode()


SIGNER, PUBLIC = new_key()
WRONG_SIGNER, _ = new_key()


class FakeGoogle:
    """Does what Google does: checks the code, the secrets and PKCE, and signs a token. `change`: facts of a bad token."""

    def __init__(self):
        self.codes, self.change, self.signer, self.status = {}, {}, SIGNER, 200

    def user_agrees(self, address, sub="111", email="ana@example.com"):
        """The user signs in at Google. Returns the address that Google sends the browser to."""
        asked = {k: v[0] for k, v in parse_qs(urlsplit(address).query).items()}
        code = f"code-{len(self.codes)}"
        self.codes[code] = (asked, sub, email)
        return f"{urlsplit(asked['redirect_uri']).path}?code={code}&state={asked['state']}"

    def post(self, url, data, timeout):
        asked, sub, email = self.codes.pop(data["code"])
        proof = base64.urlsafe_b64encode(hashlib.sha256(data["code_verifier"].encode()).digest()).rstrip(b"=").decode()
        assert url == "https://oauth2.googleapis.com/token" and asked["code_challenge"] == proof
        assert data["client_secret"] == "the-secret" and data["redirect_uri"] == asked["redirect_uri"]
        now = int(time.time())
        facts = {"iss": "https://accounts.google.com", "aud": "the-client", "sub": sub, "email": email,
                 "email_verified": True,
                 "nonce": asked["nonce"], "iat": now, "exp": now + 3600, **self.change}
        return httpx.Response(self.status, json={"id_token": jwt.encode(self.signer, facts).decode()})


@pytest.fixture
def google(server, monkeypatch):  # noqa: F811
    fake = FakeGoogle()
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "the-client")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "the-secret")
    monkeypatch.setattr(google_login, "httpx", SimpleNamespace(post=fake.post))
    monkeypatch.setattr(id_token, "_fetch_certs", lambda request, url: {"key-1": PUBLIC})
    yield fake
    for sub in ("111", "222"):                               # the next test starts without accounts
        user = users.google_user(google_login.Person(sub, "x"))
        if user:
            api.SPACES.delete(user.id)


def sign_in(client, google, **person):
    go = client.get("/login/google", follow_redirects=False)
    assert go.status_code == 303 and go.headers["location"].startswith("https://accounts.google.com/")
    return client.get(google.user_agrees(go.headers["location"], **person), follow_redirects=False)


def who(client):
    return client.get("/me").json()["user"]


# ---- it works

def test_the_first_sign_in_makes_an_account_and_the_next_finds_it(google):
    laptop, phone = browser(), browser()
    back = sign_in(laptop, google)
    assert back.headers["location"] == "/" and "httponly" in back.headers["set-cookie"].lower()
    assert who(laptop)["kind"] == "google" and who(laptop)["name"] == "ana@example.com" and len(names(laptop)) == 11
    upload(laptop)
    sign_in(phone, google, email="ana.new@example.com")      # the same person with a new address
    assert who(phone)["key"] == who(laptop)["key"] and who(phone)["name"] == "ana.new@example.com"
    assert "secret.txt" in names(phone)


def test_another_person_gets_another_account(google):
    ana, bob = browser(), browser()
    sign_in(ana, google)
    upload(ana)
    sign_in(bob, google, sub="222", email="ana@example.com")  # the same email, but not the same person
    assert who(bob)["key"] != who(ana)["key"] and "secret.txt" not in names(bob)


def test_a_guest_keeps_the_files_and_chats(google, guest, gemini, monkeypatch):  # noqa: F811
    client = guest()
    upload(client)
    ask(client, conversation_id="c", title="My chat")
    sign_in(client, google)
    assert who(client)["kind"] == "google" and "secret.txt" in names(client)
    assert client.get("/chats").json()["chats"][0]["title"] == "My chat"
    now = users._now()
    monkeypatch.setattr(users, "_now", lambda: now + 25 * 3600)
    api.SPACES.clean_up()
    assert "secret.txt" in names(client)                     # not a guest any more


def test_a_guest_with_an_account_brings_the_new_files_there(google, guest, gemini):  # noqa: F811
    home, client = browser(), guest()
    sign_in(home, google)
    upload(home, "notes.txt", b"Notes of the account.")
    home.delete("/files/sun.html")
    upload(client)
    upload(client, "notes.txt", b"Notes of the guest.")
    ask(client, conversation_id="c", title="My chat")
    sign_in(client, google)
    assert who(client)["key"] == who(home)["key"]
    assert "secret.txt" in names(home) and "sun.html" not in names(home)
    account = users.google_user(google_login.Person("111", "x"))
    assert (spaces.Spaces.folder(account.id) / "docs" / "notes.txt").read_bytes() == b"Notes of the account."
    assert [c["title"] for c in home.get("/chats").json()["chats"]] == ["My chat"]
    assert client.id not in users.all_ids() and not spaces.Spaces.folder(client.id).exists()


def test_sign_out_and_delete_the_account(google, gemini):
    client = browser()
    sign_in(client, google)
    token = client.cookies[api.COOKIE]
    ask(client, conversation_id="c")
    assert client.post("/logout").status_code == 200 and who(client) is None
    thief = browser()
    thief.cookies.set(api.COOKIE, token)                     # a copy of the old cookie
    assert who(thief) is None
    sign_in(client, google)
    assert len(client.get("/chats").json()["chats"]) == 1    # the data waited
    account = users.google_user(google_login.Person("111", "x"))
    assert client.post("/leave").status_code == 200
    assert users.google_user(google_login.Person("111", "x")) is None
    assert chats.all_of(account.id) == [] and not spaces.Spaces.folder(account.id).exists()


def test_a_session_ends_after_30_days(google, monkeypatch):
    client = browser()
    sign_in(client, google)
    now = users._now()
    monkeypatch.setattr(users, "_now", lambda: now + 29 * 24 * 3600)
    assert who(client)
    monkeypatch.setattr(users, "_now", lambda: now + 31 * 24 * 3600)
    assert who(client) is None


# ---- attacks

def failed(client, reply):
    return reply.headers["location"] == "/?login=failed" and who(client) is None


def test_the_answer_must_belong_to_this_browser(google):
    attacker, victim = browser(), browser()
    link = google.user_agrees(attacker.get("/login/google", follow_redirects=False).headers["location"])
    assert failed(victim, victim.get(link, follow_redirects=False))       # a link in an email, for example
    victim.get("/login/google", follow_redirects=False)                   # also with a sign-in of their own
    assert failed(victim, victim.get(link, follow_redirects=False))


def test_an_answer_works_once_and_not_too_late(google, monkeypatch):
    client = browser()
    state = client.get("/login/google", follow_redirects=False)
    link, cookie = google.user_agrees(state.headers["location"]), client.cookies[api.LOGIN_COOKIE]
    assert client.get(link, follow_redirects=False).headers["location"] == "/"
    other = browser()
    other.cookies.set(api.LOGIN_COOKIE, cookie)
    assert failed(other, other.get(link, follow_redirects=False))

    # Google refuses a used code too, and that would hide a fault of ours: so look at our side alone
    users.save_login("s", "nonce", "verifier")
    assert users.take_login("s") == ("nonce", "verifier") and users.take_login("s") is None

    late = browser()
    link = google.user_agrees(late.get("/login/google", follow_redirects=False).headers["location"])
    now = users._now()
    monkeypatch.setattr(users, "_now", lambda: now + users.LOGIN_SECONDS + 1)
    assert failed(late, late.get(link, follow_redirects=False))


@pytest.mark.parametrize("change", [
    {"aud": "another-app"}, {"iss": "https://evil.example"}, {"nonce": "another-login"}, {"nonce": None},
    {"iat": 1_000, "exp": 2_000}], ids=["for another app", "not from Google", "another login", "no nonce", "old"])
def test_a_bad_token_is_refused(google, change):
    google.change = change
    client = browser()
    assert failed(client, sign_in(client, google))


def test_a_token_with_a_wrong_signature_is_refused(google):
    google.signer = WRONG_SIGNER
    client = browser()
    assert failed(client, sign_in(client, google))


def test_the_old_token_of_a_guest_ends_at_the_sign_in(google, guest):  # noqa: F811
    client = guest()
    known = client.cookies[api.COOKIE]                       # somebody else knows it
    sign_in(client, google)
    thief = browser()
    thief.cookies.set(api.COOKIE, known)
    assert who(client) and who(thief) is None


# ---- problems

def test_cancel_and_google_down(google):
    client = browser()
    back = client.get("/login/google/callback?error=access_denied", follow_redirects=False)
    assert back.headers["location"] == "/?login=cancelled"
    google.status = 500
    assert failed(client, sign_in(client, google))


def test_nothing_private_in_the_log(google):
    client = browser()
    sign_in(client, google)
    google.change = {"aud": "x"}
    sign_in(browser(), google)
    text = str(list(log.read_events()))
    assert "sign_in" in text
    for secret in ("ana@example.com", "code-0", "the-secret", client.cookies[api.COOKIE]):
        assert secret not in text


def test_localhost_goes_to_the_address_that_google_knows(google):
    here = browser()
    here.base_url = "http://localhost:8000"
    assert here.get("/login/google", follow_redirects=False).headers["location"] == "http://127.0.0.1:8000/login/google"


def test_without_the_settings_there_is_no_google(server):  # noqa: F811
    client = browser()
    assert client.get("/me").json()["google"] is False
    assert client.get("/login/google").status_code == client.get("/login/google/callback").status_code == 404


@pytest.mark.parametrize("name, value, message", [
    ("GOOGLE_CLIENT_ID", "x", "belong together"), ("RAG_PUBLIC_URL", "http://doctalkie.example", "https")])
def test_half_a_setup_is_refused(monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)
    with pytest.raises(config.ConfigError, match=message):
        config.check()
