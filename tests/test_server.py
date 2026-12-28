import asyncio
import base64
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from urllib.parse import parse_qs, urlsplit

import pytest

from memorbit import Memory, SQLiteStore

pytest.importorskip("mcp")
import httpx2
import jwt
import uvicorn
from cryptography.hazmat.primitives.asymmetric import rsa
from mcp import Client
from mcp.client.auth import OAuthClientProvider
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import AuthorizationCodeResult, OAuthClientMetadata
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from memorbit.server import Settings, create_app, main

SECRET = "a secret for tests only, 32 or more"
APP = "https://claude.ai/api/mcp/auth_callback"
VERIFIER = "v" * 43


def challenge_for(verifier):
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


CHALLENGE = challenge_for(VERIFIER)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextmanager
def running(app, port):
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        assert thread.is_alive()
        time.sleep(0.01)
    try:
        yield
    finally:
        server.should_exit = True
        thread.join()


class Provider:
    """An OpenID Connect provider that signs in whoever a test says."""

    def __init__(self, port):
        self.issuer = f"http://127.0.0.1:{port}"
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.signing_key = self.key
        self.person = {"sub": "1", "email": "ann@example.com", "email_verified": True}
        self.changes = {}
        self.prompt = None  # providers refuse a value that they don't know
        self.nonces = {}
        self.app = Starlette(
            routes=[
                Route("/.well-known/openid-configuration", self.about),
                Route("/keys", self.keys),
                Route("/token", self.token, methods=["POST"]),
            ]
        )

    def about(self, request):
        return JSONResponse(
            {
                "issuer": self.issuer,
                "authorization_endpoint": f"{self.issuer}/authorize",
                "token_endpoint": f"{self.issuer}/token",
                "jwks_uri": f"{self.issuer}/keys",
            }
        )

    def keys(self, request):
        public = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key()))
        return JSONResponse({"keys": [public | {"kid": "k", "alg": "RS256", "use": "sig"}]})

    def sign_in(self, url):
        """What happens on the provider's own pages. Returns the way back."""
        query = {name: value for name, [value] in parse_qs(urlsplit(url).query).items()}
        code = f"code{len(self.nonces)}"
        assert query.get("prompt") == self.prompt
        self.nonces[code] = (query["nonce"], query["code_challenge"], dict(self.person))
        return f"{query['redirect_uri']}?code={code}&state={query['state']}"

    async def token(self, request):
        form = await request.form()
        assert request.headers["authorization"].startswith("Basic ")
        nonce, challenge, person = self.nonces.pop(form["code"])
        assert len(form["code_verifier"]) >= 43
        assert challenge_for(form["code_verifier"]) == challenge
        claims = {
            "iss": self.issuer,
            "aud": "memorbit",
            "iat": int(time.time()),
            "exp": int(time.time()) + 300,
            "nonce": nonce,
            **person,
            **self.changes,
        }
        token = jwt.encode(claims, self.signing_key, "RS256", headers={"kid": "k"})
        return JSONResponse({"id_token": token, "access_token": "x", "token_type": "Bearer"})


class Hosted:
    """A running memorbit server with its identity provider."""

    def __init__(self, tmp_path):
        self.provider = Provider(free_port())
        self.port = free_port()
        self.url = f"http://localhost:{self.port}"
        self.memory = Memory(SQLiteStore(tmp_path / "memory.db"))

    def settings(self, **changes):
        values = {
            "url": self.url,
            "secret": SECRET,
            "issuer": self.provider.issuer,
            "client_id": "memorbit",
            "client_secret": "hush",
            "allow": ("ann@example.com", "sam@example.com"),
        }
        return Settings(**values | changes)

    @contextmanager
    def serve(self, **changes):
        with running(create_app(self.memory, self.settings(**changes)), self.port):
            yield

    # One browser is one httpx2 client, because it keeps cookies.

    def browser(self):
        return httpx2.Client(base_url=self.url)

    def register(self, **changes):
        app = {"client_name": "Claude", "redirect_uris": [APP]}
        app |= {"token_endpoint_auth_method": "none"} | changes
        return httpx2.post(f"{self.url}/register", json=app)

    def start(self, browser, app, **changes):
        """Open the page that asks for consent."""
        query = {
            "response_type": "code",
            "client_id": app,
            "redirect_uri": APP,
            "code_challenge": CHALLENGE,
            "code_challenge_method": "S256",
            "state": "the app's state",
            "resource": f"{self.url}/mcp",
        }
        return browser.get("/authorize", params=query | changes, follow_redirects=True)

    def agree(self, browser, page):
        form = re.search(r'name="form" value="([^"]+)"', page.text)[1]
        return browser.post("/consent", data={"form": form})

    def sign_in(self, app, browser=None):
        """Everything up to the provider's way back."""
        browser = browser or self.browser()
        agreed = self.agree(browser, self.start(browser, app))
        assert agreed.status_code == 303
        return browser.get(self.provider.sign_in(agreed.headers["location"]))

    def code(self, app):
        finished = self.sign_in(app)
        assert finished.status_code == 303, finished.text
        query = parse_qs(urlsplit(finished.headers["location"]).query)
        assert query["state"] == ["the app's state"]
        return query["code"][0]

    def trade(self, app, code, **changes):
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": APP,
            "client_id": app,
            "code_verifier": VERIFIER,
        }
        return httpx2.post(f"{self.url}/token", data=data | changes)

    def refresh(self, app, token):
        data = {"grant_type": "refresh_token", "refresh_token": token, "client_id": app}
        return httpx2.post(f"{self.url}/token", data=data)

    def tokens(self):
        app = self.register().json()["client_id"]
        return app, self.trade(app, self.code(app)).json()

    def call(self, token):
        """The status of a request to the connector itself."""
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        headers = {"Accept": "application/json, text/event-stream"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return httpx2.post(f"{self.url}/mcp", json=body, headers=headers)


@pytest.fixture
def hosted(tmp_path):
    hosted = Hosted(tmp_path)
    with running(hosted.provider.app, urlsplit(hosted.provider.issuer).port):
        yield hosted
    hosted.memory.close()


class Storage:
    tokens = client = None

    async def get_tokens(self):
        return self.tokens

    async def set_tokens(self, tokens):
        self.tokens = tokens

    async def get_client_info(self):
        return self.client

    async def set_client_info(self, client):
        self.client = client


def test_two_people_connect_and_reach_only_their_own_memories(hosted):
    """The whole way, with the sign-in code of the official MCP client."""

    async def connect(person, work):
        browser = httpx2.AsyncClient(base_url=hosted.url)
        back = {}

        async def open_browser(url):
            page = await browser.get(url, follow_redirects=True)
            form = re.search(r'name="form" value="([^"]+)"', page.text)[1]
            agreed = await browser.post("/consent", data={"form": form})
            hosted.provider.person = person
            way_back = hosted.provider.sign_in(agreed.headers["location"])
            finished = await browser.get(way_back)
            back.update(parse_qs(urlsplit(finished.headers["location"]).query))

        async def wait_for_app():
            return AuthorizationCodeResult(code=back["code"][0], state=back["state"][0])

        about = OAuthClientMetadata(client_name="Claude", redirect_uris=[APP])
        auth = OAuthClientProvider(
            f"{hosted.url}/mcp", about, Storage(), open_browser, wait_for_app
        )
        async with (
            httpx2.AsyncClient(auth=auth) as http,
            Client(streamable_http_client(f"{hosted.url}/mcp", http_client=http)) as client,
        ):
            return await work(client)

    async def call(client, tool, **arguments):
        result = await client.call_tool(tool, arguments)
        assert not result.is_error, result.content
        return result.content[0].text

    ann = {"sub": "1", "email": "ann@example.com", "email_verified": True}
    sam = {"sub": "2", "email": "Sam@example.com", "email_verified": True}
    both_in = asyncio.Barrier(2) if sys.version_info >= (3, 11) else None

    async def everyone():
        async def ann_works(client):
            if both_in:
                await both_in.wait()
            for number in range(10):
                await call(client, "save_memory", text=f"Ann likes tea {number}")
            return await call(client, "list_memories")

        async def sam_works(client):
            if both_in:
                await both_in.wait()
            for number in range(10):
                await call(client, "save_memory", text=f"Sam likes tea {number}")
            [secret, *_] = hosted.memory.recent(user_id=f"{hosted.provider.issuer}#1") or [None]
            if secret:
                answer = await call(client, "forget_memory", memory_id=secret.id)
                assert answer.startswith("Nothing")
                answer = await call(client, "save_memory", text="Mine", replaces=secret.id)
                assert answer.startswith("Nothing")
            found = await client.call_tool(
                "search_memory", {"query": "likes tea", "user_id": f"{hosted.provider.issuer}#1"}
            )
            assert "Ann" not in found.content[0].text
            return await call(client, "list_memories")

        return await asyncio.gather(connect(ann, ann_works), connect(sam, sam_works))

    with hosted.serve():
        anns, sams = asyncio.run(everyone())
    assert anns.count("Ann likes tea") == 10 and "Sam" not in anns
    assert sams.count("Sam likes tea") == 10 and "Ann" not in sams
    for number, name in (("1", "Ann"), ("2", "Sam")):
        kept = hosted.memory.recent(limit=50, user_id=f"{hosted.provider.issuer}#{number}")
        assert len(kept) == 10 and all(record.text.startswith(name) for record in kept)


def test_apps_find_out_how_to_sign_in(hosted):
    with hosted.serve():
        refused = hosted.call(None)
        assert refused.status_code == 401
        about = re.search(r'resource_metadata="([^"]+)"', refused.headers["www-authenticate"])[1]
        resource = httpx2.get(about).json()
        assert resource["resource"] == f"{hosted.url}/mcp"
        [issuer] = resource["authorization_servers"]
        server = httpx2.get(f"{issuer}/.well-known/oauth-authorization-server").json()
        assert server["issuer"] == issuer
        assert server["registration_endpoint"] == f"{hosted.url}/register"
        assert server["code_challenge_methods_supported"] == ["S256"]
        assert "offline_access" in server["scopes_supported"]
        app = hosted.register(scope="memory offline_access").json()["client_id"]
        page = hosted.start(hosted.browser(), app, scope="memory offline_access")
        assert "Continue to sign in" in page.text
        assert httpx2.get(f"{hosted.url}/health").text == "ok"


def test_an_app_with_a_secret_must_use_it(hosted):
    with hosted.serve():
        app = hosted.register(token_endpoint_auth_method="client_secret_post").json()
        code = hosted.code(app["client_id"])
        assert hosted.trade(app["client_id"], code).status_code == 401
        assert hosted.trade(app["client_id"], code, client_secret="wrong").status_code == 401
        good = hosted.trade(app["client_id"], code, client_secret=app["client_secret"])
        assert hosted.call(good.json()["access_token"]).status_code == 200


def test_only_real_access_tokens_open_the_connector(hosted):
    with hosted.serve():
        app, tokens = hosted.tokens()
        code = hosted.code(app)
        assert hosted.call(tokens["access_token"]).status_code == 200
        for wrong in (tokens["refresh_token"], code, app, tokens["access_token"][:-4], "x"):
            assert hosted.call(wrong).status_code == 401
    # The same address after the owner changed the secret.
    with hosted.serve(secret=SECRET[::-1]):
        assert hosted.call(tokens["access_token"]).status_code == 401
        assert hosted.refresh(app, tokens["refresh_token"]).status_code == 401
    # Another server with the same secret.
    other = create_app(hosted.memory, hosted.settings(url="https://other.example.com"))
    port = free_port()
    with running(other, port):
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}
        assert httpx2.post(f"http://localhost:{port}/mcp", headers=headers).status_code == 401


def test_a_restart_signs_nobody_out(hosted):
    with hosted.serve():
        app, tokens = hosted.tokens()
    with hosted.serve():
        assert hosted.call(tokens["access_token"]).status_code == 200
        assert hosted.refresh(app, tokens["refresh_token"]).status_code == 200


def test_a_code_works_once_and_only_for_the_app_that_asked(hosted):
    with hosted.serve():
        app = hosted.register().json()["client_id"]
        other = hosted.register(client_name="Other").json()["client_id"]
        code = hosted.code(app)
        assert hosted.trade(other, code).json()["error"] == "invalid_grant"
        assert hosted.trade(app, code, code_verifier="w" * 43).json()["error"] == "invalid_grant"
        assert hosted.trade(app, code).status_code == 200
        assert hosted.trade(app, code).json()["error"] == "invalid_grant"
        tokens = hosted.trade(app, hosted.code(app)).json()
        assert hosted.refresh(other, tokens["refresh_token"]).status_code == 400


def test_nobody_stays_signed_in_for_ever(hosted, monkeypatch):
    with hosted.serve():
        app, tokens = hosted.tokens()
        real = time.time

        def days_later(days):
            monkeypatch.setattr(time, "time", lambda: real() + days * 86400)

        days_later(1)
        assert hosted.call(tokens["access_token"]).status_code == 401
        days_later(29)
        renewed = hosted.refresh(app, tokens["refresh_token"]).json()
        assert hosted.call(renewed["access_token"]).status_code == 200
        days_later(31)
        for token in (tokens, renewed):
            assert hosted.refresh(app, token["refresh_token"]).json()["error"] == "invalid_grant"


def test_a_sign_in_needs_consent_in_the_same_browser(hosted):
    with hosted.serve():
        app = hosted.register().json()["client_id"]
        victim, attacker = hosted.browser(), hosted.browser()
        page = hosted.start(attacker, app)
        # Another site can't agree for a person: it has neither the cookie nor the form value.
        assert victim.post("/consent", data={"form": "x"}).status_code == 400
        assert hosted.agree(victim, page).status_code == 400
        hosted.start(victim, app)
        assert hosted.agree(victim, page).status_code == 400
        # An attacker who agreed can't have someone else finish the sign-in.
        agreed = hosted.agree(attacker, page)
        way_back = hosted.provider.sign_in(agreed.headers["location"])
        assert victim.get(way_back).status_code == 400
        assert attacker.get(way_back).status_code == 303
        # The way back works only after agreeing.
        assert victim.get("/callback?code=x&state=y").status_code == 400
        assert victim.get("/consent?request=x").status_code == 400


def test_the_page_shows_where_the_memories_go(hosted):
    evil = "https://claude.ai@evil.example/back"
    with hosted.serve():
        app = hosted.register(client_name="<script>Claude", redirect_uris=[evil])
        page = hosted.start(hosted.browser(), app.json()["client_id"], redirect_uri=evil)
        assert "<b>evil.example</b>" in page.text
        assert "&lt;script&gt;Claude" in page.text and "<script>" not in page.text
        assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
        cookie = page.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=lax" in cookie


def test_apps_cannot_ask_for_unsafe_ways_back(hosted):
    with hosted.serve():
        for uri in ("http://example.com/back", "javascript:alert(1)//x", "data:text/html,x"):
            assert hosted.register(redirect_uris=[uri]).status_code == 400
        for uri in ("http://localhost:3000/back", "cursor://anysphere.cursor-mcp/oauth/callback"):
            assert hosted.register(redirect_uris=[uri]).status_code == 201
        assert hosted.register(redirect_uris=[APP + "x" * 3000]).status_code == 400
        app = hosted.register().json()["client_id"]
        other = hosted.start(hosted.browser(), app, redirect_uri="https://evil.example")
        assert other.status_code == 400
        browser = hosted.browser()
        query = {"response_type": "code", "client_id": app, "code_challenge": CHALLENGE}
        for change in ({"resource": "https://evil.example/mcp"}, {"state": "x" * 4000}):
            refused = browser.get("/authorize", params=query | change)
            assert refused.headers["location"].startswith(f"{APP}?error=invalid_")


@pytest.mark.parametrize(
    ("allow", "person", "welcome"),
    [
        (["ann@example.com"], {}, True),
        ([" Ann@Example.com "], {"email": "ANN@example.com"}, True),
        (["sam@example.com"], {}, False),
        (["@example.com"], {}, True),
        (["@example.com"], {"email": "ann@evil-example.com"}, False),
        (["@example.com"], {"email": "ann@example.com@evil.com"}, False),
        (["ann@example.com", "@example.com"], {"email_verified": False}, False),
        (["ann@example.com"], {"email_verified": None}, False),
        (["*"], {"email": "", "email_verified": None}, True),
    ],
)
def test_only_people_on_the_list_get_in(hosted, allow, person, welcome):
    hosted.provider.person |= person
    with hosted.serve(allow=tuple(allow)):
        app = hosted.register().json()["client_id"]
        assert hosted.sign_in(app).status_code == (303 if welcome else 403)


def test_removing_someone_from_the_list_works_at_once(hosted):
    with hosted.serve():
        app, tokens = hosted.tokens()
    with hosted.serve(allow=("sam@example.com",)):
        assert hosted.call(tokens["access_token"]).status_code == 401
        assert hosted.refresh(app, tokens["refresh_token"]).status_code == 400


def test_a_google_account_with_a_foreign_address_is_not_in_the_domain(hosted, monkeypatch):
    # The provider plays Google: same answers, under Google's name.
    google, real = "https://accounts.google.com", hosted.provider.issuer
    hosted.provider.changes = {"iss": google}
    hosted.provider.prompt = "select_account"

    async def discover(self):
        ends = {
            "authorization_endpoint": "authorize",
            "token_endpoint": "token",
            "jwks_uri": "keys",
        }
        return {"issuer": google} | {name: f"{real}/{end}" for name, end in ends.items()}

    monkeypatch.setattr("memorbit.server._SignIn._discover", discover)
    with hosted.serve(issuer=google, allow=("@example.com",)):
        app = hosted.register().json()["client_id"]
        assert hosted.sign_in(app).status_code == 403
        hosted.provider.person["hd"] = "example.com"
        assert hosted.sign_in(app).status_code == 303


@pytest.mark.parametrize(
    "changes",
    [
        {"aud": "another app"},
        {"iss": "https://evil.example"},
        {"nonce": "another sign-in"},
        {"exp": 1},
        "another key",
    ],
)
def test_a_wrong_proof_of_identity_is_refused(hosted, changes):
    if changes == "another key":
        hosted.provider.signing_key = rsa.generate_private_key(65537, 2048)
    else:
        hosted.provider.changes = changes
    with hosted.serve():
        app = hosted.register().json()["client_id"]
        assert hosted.sign_in(app).status_code == 502


def test_cancelling_at_the_provider_goes_back_to_the_app(hosted):
    with hosted.serve():
        app = hosted.register().json()["client_id"]
        browser = hosted.browser()
        agreed = hosted.agree(browser, hosted.start(browser, app))
        [state] = parse_qs(urlsplit(agreed.headers["location"]).query)["state"]
        back = browser.get("/callback", params={"error": "access_denied", "state": state})
        assert back.headers["location"].startswith(f"{APP}?error=access_denied")


GOOD = {
    "MEMORBIT_URL": "https://memory.example.com",
    "MEMORBIT_SECRET": SECRET,
    "MEMORBIT_OIDC_ISSUER": "https://accounts.google.com",
    "MEMORBIT_OIDC_CLIENT_ID": "id",
    "MEMORBIT_OIDC_CLIENT_SECRET": "hush",
    "MEMORBIT_ALLOW": "ann@example.com, @example.org",
    "MEMORBIT_STORE": "ftp://localhost/x",
}


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"MEMORBIT_ALLOW": "", "MEMORBIT_SECRET": ""}, "set MEMORBIT_SECRET, MEMORBIT_ALLOW"),
        ({"MEMORBIT_STORE": ""}, "set MEMORBIT_STORE"),
        ({"MEMORBIT_EMBEDDER": "openai"}, 'can only be "local"'),
        ({"MEMORBIT_URL": "http://memory.example.com"}, "must start with https://"),
        ({"MEMORBIT_URL": "https://example.com/memory"}, "must look like"),
        ({"MEMORBIT_OIDC_ISSUER": "http://example.com"}, "must start with https://"),
        ({"MEMORBIT_SECRET": "short"}, "at least 32"),
        ({"MEMORBIT_ALLOW": "example.com"}, "not an email address"),
        ({"MEMORBIT_ALLOW": "@"}, "not an email address"),
        ({}, "ftp:// is not one of"),
    ],
)
def test_wrong_server_settings_are_explained(changes, problem, monkeypatch, capsys):
    for name, value in (GOOD | changes).items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as stopped:
        main([])
    assert problem in capsys.readouterr().err + str(stopped.value)


def test_the_command_starts_the_server(tmp_path):
    port = str(free_port())
    settings = GOOD | {"MEMORBIT_STORE": str(tmp_path / "memory.db"), "PORT": port}
    server = subprocess.Popen(
        [sys.executable, "-m", "memorbit.server"], env={**os.environ, **settings}
    )
    try:
        for _ in range(200):
            try:
                assert httpx2.get(f"http://127.0.0.1:{port}/health").text == "ok"
                break
            except httpx2.ConnectError:
                assert server.poll() is None
                time.sleep(0.1)
        else:
            pytest.fail("the server did not start")
    finally:
        server.terminate()
        server.wait()
