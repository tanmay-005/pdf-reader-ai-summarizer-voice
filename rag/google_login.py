"""
SIGN IN WITH GOOGLE (Phase 8.4, part 3)
=======================================

Registration and login in one button. We never see a password. The protocol is
OpenID Connect, "authorization code" flow with PKCE:

  1. begin():  the browser goes to Google, with three random values:
       state      comes back with the answer, and must fit the browser's cookie.
                  Else somebody could log you in to THEIR account (login CSRF).
       nonce      comes back inside the signed token: the token is for THIS login.
       challenge  the hash of a secret (PKCE). Only who has the secret can use
                  the code, so a stolen code is useless.
  2. The user signs in at Google. Google sends the browser back with a one-time CODE.
  3. finish(): our server sends the code, our client secret and the PKCE secret
     to Google, and gets an ID TOKEN: a small text signed by Google. The
     signature, the issuer, the receiver (us) and the time are checked.

We ask only for the email address, to show "Signed in as ...". The account is
found by `sub`, Google's fixed number for a person; an email can change.

It is free. The client id and secret come from console.cloud.google.com:
docs/RAG_LEARNING_NOTES.md, section 41, has the steps.
"""

import base64
import hashlib
import secrets
from typing import NamedTuple
from urllib.parse import urlencode, urlsplit

import httpx

from rag import config, users

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
CALLBACK = "/login/google/callback"
SECONDS = 10                   # for each call to Google


class LoginError(Exception):
    """The sign-in did not work. The text is for the log: it has no code, token or email."""


class Person(NamedTuple):
    sub: str
    email: str


def available():
    return bool(config.get("RAG_ACCOUNTS") and config.get("GOOGLE_CLIENT_ID"))


def public_url():
    """
    The address of the app as the browser sees it. It is a setting, and not
    taken from the request: a request can lie about it ("Host" header).
    """
    return (config.get("RAG_PUBLIC_URL") or f"http://127.0.0.1:{config.get('RAG_PORT')}").rstrip("/")


def is_https():
    return urlsplit(public_url()).scheme == "https"


def _challenge(verifier):
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()


def begin():
    """(the address at Google, state). The state also goes into a cookie."""
    state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(3))
    users.save_login(state, nonce, verifier)
    return AUTH_URL + "?" + urlencode({
        "client_id": config.get("GOOGLE_CLIENT_ID"), "redirect_uri": public_url() + CALLBACK,
        "response_type": "code", "scope": "openid email", "state": state, "nonce": nonce,
        "code_challenge": _challenge(verifier), "code_challenge_method": "S256",
        "prompt": "select_account"}), state


def finish(code, state, cookie_state):
    """The Person who signed in, or a LoginError."""
    if not (code and state and cookie_state and secrets.compare_digest(state.encode(), cookie_state.encode())):
        raise LoginError("state does not fit the cookie")
    saved = users.take_login(state)              # works once
    if saved is None:
        raise LoginError("unknown or old login")
    nonce, verifier = saved
    try:
        reply = httpx.post(TOKEN_URL, timeout=SECONDS, data={
            "grant_type": "authorization_code", "code": code, "redirect_uri": public_url() + CALLBACK,
            "client_id": config.get("GOOGLE_CLIENT_ID"), "client_secret": config.get("GOOGLE_CLIENT_SECRET"),
            "code_verifier": verifier})
        if reply.status_code != 200:
            raise LoginError(f"Google refused the code: {reply.status_code}")
        facts = _checked(reply.json()["id_token"])
    except LoginError:
        raise
    except Exception as e:                       # no internet, no JSON, a wrong signature ...
        raise LoginError(type(e).__name__) from None
    if not secrets.compare_digest(str(facts.get("nonce", "")).encode(), nonce.encode()):
        raise LoginError("wrong nonce")
    # Only an address that Google has checked: the admin is found by it (RAG_ADMIN_EMAIL)
    return Person(facts["sub"], str(facts["email"]) if facts.get("email") and facts.get("email_verified") is True
                  else "Google user")


def _checked(token):
    """What the token says, after the check of signature, issuer, receiver and time."""
    import requests                              # imported here: only needed for a sign-in
    from google.auth.transport.requests import Request
    from google.oauth2 import id_token
    with requests.Session() as session:          # Google's public keys, over https
        return id_token.verify_oauth2_token(token, Request(session=session), config.get("GOOGLE_CLIENT_ID"),
                                            clock_skew_in_seconds=10)
