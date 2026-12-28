"""A memory server for claude.ai, ChatGPT and other apps that connect over the internet.

Needs `pip install memorbit[server]`. You host it as `memorbit-server`, and people
sign in with an identity provider that you choose, such as Google. Each person
reaches only their own memories. docs/hosting.md has the setup steps.

Two sign-ins are chained. The app (Claude, say) sends the person here with OAuth, and
this server sends them on to the identity provider with OpenID Connect. The app only
ever gets tokens made here, which are good for nothing else.

The server keeps no list of apps, sign-ins or tokens. Each of them is handed out as an
encrypted text that only this server can make or read, so restarts lose nothing and
several copies can run side by side.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import html
import json
import logging
import os
import secrets
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.metadata import version
from typing import Any, Literal
from urllib.parse import quote, urlencode, urlsplit

try:
    import httpx2
    import jwt
    import uvicorn
    from cryptography.fernet import Fernet, InvalidToken
    from mcp.server import MCPServer
    from mcp.server.auth.middleware.auth_context import get_access_token
    from mcp.server.auth.provider import (
        AccessToken,
        AuthorizationCode,
        AuthorizationParams,
        AuthorizeError,
        OAuthAuthorizationServerProvider,
        RefreshToken,
        RegistrationError,
        TokenError,
        construct_redirect_uri,
    )
    from mcp.server.auth.settings import AuthSettings
    from mcp.server.transport_security import TransportSecuritySettings
    from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
    from pydantic import AnyUrl
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
except ImportError as error:
    raise ImportError(
        'memorbit-server needs more packages: pip install "memorbit[server]"'
    ) from error

from ._core import Memory, StorageError
from .mcp import INSTRUCTIONS, add_tools, open_memory, open_store
from .tools import MemoryTools

__all__ = ["Settings", "create_app", "main"]

SCOPE = "memory"
OFFLINE = "offline_access"
MINUTE = 60
SIGN_IN_TIME = 10 * MINUTE
CODE_TIME = MINUTE
ACCESS_TIME = 60 * MINUTE
# After this long, people sign in with the identity provider again.
REFRESH_TIME = 30 * 24 * 60 * MINUTE

# Signatures that only the provider can make. Never add "none" or an HS one.
ID_TOKEN_ALGORITHMS = ["RS256", "RS384", "RS512", "PS256", "ES256", "ES384", "EdDSA"]

# They support prompt=select_account without saying so in their settings.
ACCOUNT_CHOOSERS = ("accounts.google.com", "login.microsoftonline.com")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    """How a hosted server is reached, and who may sign in."""

    url: str
    """The public address of the server, such as https://memory.example.com."""
    secret: str = field(repr=False)
    """At least 32 random characters. Changing it signs everyone out."""
    issuer: str
    """The address of the OpenID Connect provider, such as https://accounts.google.com."""
    client_id: str
    client_secret: str = field(repr=False)
    allow: tuple[str, ...]
    """Who may sign in: email addresses, @example.com for a whole domain, or * for anyone
    who has an account with the provider."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "url", self.url.rstrip("/"))
        object.__setattr__(
            self, "allow", tuple(entry.strip().lower() for entry in self.allow if entry.strip())
        )
        address = urlsplit(self.url)
        if address.path or address.query or address.fragment or not address.hostname:
            raise ValueError("the public address must look like https://memory.example.com")
        for name, url in (("public address", self.url), ("identity provider", self.issuer)):
            if not _is_private(url):
                raise ValueError(f"the {name} must start with https://")
        if len(self.secret) < 32:
            raise ValueError("the secret must have at least 32 random characters")
        if not self.allow:
            raise ValueError("nobody is allowed to sign in")
        for entry in self.allow:
            if entry != "*" and ("@" not in entry or entry.endswith("@")):
                raise ValueError(f"{entry!r} is not an email address, @domain or *")

    @classmethod
    def from_environment(cls, variables: Mapping[str, str] = os.environ) -> Settings:
        """Read the MEMORBIT_ variables that docs/hosting.md lists."""
        names = {
            "url": "MEMORBIT_URL",
            "secret": "MEMORBIT_SECRET",
            "issuer": "MEMORBIT_OIDC_ISSUER",
            "client_id": "MEMORBIT_OIDC_CLIENT_ID",
            "client_secret": "MEMORBIT_OIDC_CLIENT_SECRET",
            "allow": "MEMORBIT_ALLOW",
        }
        missing = [name for name in names.values() if not variables.get(name, "").strip()]
        if missing:
            raise ValueError(f"set {', '.join(missing)}")
        values = {key: variables[name].strip() for key, name in names.items()}
        allow = tuple(values.pop("allow").split(","))
        return cls(**values, allow=allow)

    def allows(self, email: str, domain: str) -> bool:
        return any(entry in ("*", email, f"@{domain}") for entry in self.allow)


def create_app(memory: Memory, settings: Settings) -> Starlette:
    """Return the hosted server as an ASGI app, with the connector at /mcp.

    memorbit-server does this for you. Call it yourself to use an embedder or your own
    store, and run the result with uvicorn or another ASGI server.
    """
    sign_in = _SignIn(settings)
    server = MCPServer(
        "memorbit",
        instructions=INSTRUCTIONS,
        version=version("memorbit"),
        log_level="WARNING",
        auth_server_provider=sign_in,
        # From plain texts, because AnyHttpUrl would add a slash to the address, and apps
        # compare it exactly.
        auth=AuthSettings.model_validate(
            {
                "issuer_url": settings.url,
                "resource_server_url": sign_in.resource,
                "client_registration_options": {
                    "enabled": True,
                    # Apps ask for the second one to stay signed in. They all may.
                    "valid_scopes": [SCOPE, OFFLINE],
                    "default_scopes": [SCOPE],
                },
                "required_scopes": [SCOPE],
                # load_access_token refuses tokens for another server itself.
                "validate_token_resource": False,
            }
        ),
    )
    add_tools(server, _SignedInTools(memory))
    server.custom_route("/consent", ["GET", "POST"])(sign_in.consent)
    server.custom_route("/callback", ["GET"])(sign_in.callback)
    server.custom_route("/health", ["GET"])(_health)
    return server.streamable_http_app(
        # Without sessions, every request is checked by itself and any copy can answer it.
        stateless_http=True,
        json_response=True,
        # That check protects servers without sign-in. Here every request needs a token.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )


class _SignedInTools(MemoryTools):
    """The memory tools, for whoever sent the current request."""

    def __init__(self, memory: Memory) -> None:
        super().__init__(memory, user_id="")

    @property
    def _user_id(self) -> str:
        token = get_access_token()
        if token is None or not token.subject:
            raise PermissionError("nobody is signed in")
        return token.subject


class _SignIn(OAuthAuthorizationServerProvider[AuthorizationCode, RefreshToken, AccessToken]):
    """Signs people in with the identity provider and gives apps their tokens."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.resource = f"{settings.url}/mcp"
        self._used_codes: dict[str, float] = {}
        # The __Host- prefix stops other sites on the same domain from setting the cookie.
        # Browsers allow it only with https.
        self._secure = settings.url.startswith("https://")
        self._cookie = "__Host-memorbit" if self._secure else "memorbit"

    # Sealed texts

    def _fernet(self, use: str) -> Fernet:
        # A key for each use and server, so that nothing sealed for one passes as another.
        name = f"{use} {self.resource}".encode()
        key = hmac.digest(self._settings.secret.encode(), name, "sha256")
        return Fernet(base64.urlsafe_b64encode(key))

    def _seal(self, use: str, data: dict[str, Any]) -> str:
        return self._fernet(use).encrypt(json.dumps(data).encode()).decode()

    def _open(self, use: str, text: str) -> dict[str, Any] | None:
        """What was sealed for this use, or None if it is forged or has ended."""
        try:
            data: dict[str, Any] = json.loads(self._fernet(use).decrypt(text.encode()))
        except (InvalidToken, ValueError):
            return None
        return None if data.get("end", float("inf")) <= time.time() else data

    # Apps

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        for uri in client_info.redirect_uris or []:
            parts = urlsplit(str(uri))
            unsafe = parts.scheme in ("javascript", "data", "vbscript", "file", "blob")
            if unsafe or (parts.scheme == "http" and not _is_private(str(uri))):
                raise RegistrationError("invalid_redirect_uri", f"{uri} is not safe to return to")
        client_info.client_id = self._seal(
            "app",
            {
                "name": (client_info.client_name or "An app")[:80],
                "return": [str(uri) for uri in client_info.redirect_uris or []],
                "auth": client_info.token_endpoint_auth_method,
                "grants": client_info.grant_types,
                "secret": client_info.client_secret,
            },
        )
        if len(client_info.client_id) > 2000:
            raise RegistrationError("invalid_client_metadata", "too many or too long addresses")

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        app = self._open("app", client_id)
        if app is None:
            return None
        return OAuthClientInformationFull(
            client_id=client_id,
            client_name=app["name"],
            redirect_uris=app["return"],
            token_endpoint_auth_method=app["auth"],
            grant_types=app["grants"],
            client_secret=app["secret"],
            scope=f"{SCOPE} {OFFLINE}",
        )

    # Signing in: /authorize, /consent, the identity provider, /callback

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        if params.resource and params.resource.rstrip("/") not in (
            self.resource,
            self._settings.url,
        ):
            raise AuthorizeError("invalid_target", f"this server is {self.resource}")
        request = self._seal(
            "request",
            {
                "app": _short(client.client_id),
                "name": client.client_name,
                "return": str(params.redirect_uri),
                "explicit": params.redirect_uri_provided_explicitly,
                "state": params.state,
                "challenge": params.code_challenge,
                "end": time.time() + SIGN_IN_TIME,
            },
        )
        # The request also has to fit in a cookie, which can have 4096 characters.
        if len(request) > 3000:
            raise AuthorizeError("invalid_request", "the request is too long")
        return f"{self._settings.url}/consent?{urlencode({'request': request})}"

    async def consent(self, request: Request) -> Response:
        """Ask the person before their sign-in with the provider is passed on to an app.

        Without this, any site could register as an app and send people through a sign-in
        that they had already approved for another one.
        """
        if request.method == "GET":
            wanted = self._open("request", request.query_params.get("request", ""))
            if wanted is None:
                return _page(
                    "This link has ended", "Go back to your app and connect again.", status=400
                )
            # The cookie ties the rest of the sign-in to this browser.
            # 32 bytes make 43 characters, the fewest that a verifier may have.
            wanted |= {name: secrets.token_urlsafe(32) for name in ("form", "nonce", "verifier")}
            response = self._consent_page(wanted)
            response.set_cookie(
                self._cookie,
                self._seal("cookie", wanted),
                max_age=SIGN_IN_TIME,
                secure=self._secure,
                httponly=True,
                samesite="lax",
            )
            return response

        wanted = self._from_cookie(request)
        form = await request.form()
        if wanted is None or not _same(form.get("form"), wanted["form"]):
            return _page(
                "This page has ended", "Go back to your app and connect again.", status=400
            )
        try:
            provider = await self._discover()
        except _ProviderError as error:
            return _provider_failed(error)
        challenge = hashlib.sha256(wanted["verifier"].encode()).digest()
        query = {
            "response_type": "code",
            "client_id": self._settings.client_id,
            "redirect_uri": f"{self._settings.url}/callback",
            "scope": "openid email",
            "state": self._state(wanted),
            "nonce": wanted["nonce"],
            "code_challenge": base64.urlsafe_b64encode(challenge).decode().rstrip("="),
            "code_challenge_method": "S256",
        }
        # Let people with several accounts pick one. Providers that don't know this refuse it.
        if urlsplit(
            provider["issuer"]
        ).hostname in ACCOUNT_CHOOSERS or "select_account" in provider.get(
            "prompt_values_supported", []
        ):
            query["prompt"] = "select_account"
        return _redirect(construct_redirect_uri(provider["authorization_endpoint"], **query))

    def _consent_page(self, wanted: dict[str, Any]) -> Response:
        target = urlsplit(wanted["return"])
        place = target.hostname if target.scheme in ("http", "https") else f"{target.scheme}://"
        if place in ("localhost", "127.0.0.1", "::1"):
            place = "a program on this computer"
        return _page(
            "Connect your memories?",
            f"An app that calls itself <b>{html.escape(wanted['name'])}</b> wants to read, save "
            "and delete your memories on this server. They will be sent to:",
            f"<b>{html.escape(place or 'an unknown place')}</b>",
            "Continue only if you know this place and just started this yourself.",
            '<form method="post" action="/consent">'
            f'<input type="hidden" name="form" value="{html.escape(wanted["form"])}">'
            "<button>Continue to sign in</button></form>",
        )

    async def callback(self, request: Request) -> Response:
        """Where the identity provider sends people back to."""
        wanted = self._from_cookie(request)
        if wanted is None or not _same(request.query_params.get("state"), self._state(wanted)):
            return _page(
                "This sign-in has ended",
                "Go back to your app and connect again, in the same browser.",
                status=400,
            )
        response = await self._finish(request, wanted)
        response.delete_cookie(self._cookie, secure=self._secure, httponly=True, samesite="lax")
        return response

    async def _finish(self, request: Request, wanted: dict[str, Any]) -> Response:
        code = request.query_params.get("code")
        if not code:
            return _redirect(
                construct_redirect_uri(
                    wanted["return"],
                    error="access_denied",
                    error_description="The sign-in was not completed",
                    state=wanted["state"],
                )
            )
        try:
            person = await self._identify(code, wanted)
        except _ProviderError as error:
            return _provider_failed(error)
        if not self._settings.allows(person["email"], person["domain"]):
            who = person["email"] or "This account"
            return _page(
                "Not allowed",
                f"{html.escape(who)} may not use this server. Ask the person who runs it to add "
                "you, or connect again with another account.",
                status=403,
            )
        sealed = self._seal(
            "code",
            {
                **person,
                "id": secrets.token_urlsafe(16),
                "app": wanted["app"],
                "return": wanted["return"],
                "explicit": wanted["explicit"],
                "challenge": wanted["challenge"],
                "end": time.time() + CODE_TIME,
            },
        )
        return _redirect(
            construct_redirect_uri(wanted["return"], code=sealed, state=wanted["state"])
        )

    def _from_cookie(self, request: Request) -> dict[str, Any] | None:
        return self._open("cookie", request.cookies.get(self._cookie, ""))

    def _state(self, wanted: dict[str, Any]) -> str:
        # The person's browser first sees this after they agreed, so it also proves that.
        key = hmac.digest(self._settings.secret.encode(), b"state", "sha256")
        return hmac.new(key, wanted["form"].encode(), "sha256").hexdigest()

    # The identity provider

    async def _discover(self) -> dict[str, Any]:
        issuer = self._settings.issuer
        found = await _fetch("GET", f"{issuer.rstrip('/')}/.well-known/openid-configuration")
        # Some providers write a slash at the end, which is easy to miss when copying.
        if str(found.get("issuer")).rstrip("/") != issuer.rstrip("/"):
            raise _ProviderError(f"it calls itself {found.get('issuer')!r}, not {issuer!r}")
        for name in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
            if not _is_private(str(found.get(name))):
                raise _ProviderError(f"it gives no https address as {name}")
        return found

    async def _identify(self, code: str, wanted: dict[str, Any]) -> dict[str, str]:
        """Trade the provider's code for proof of who signed in."""
        provider = await self._discover()
        settings = self._settings
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": f"{settings.url}/callback",
            "code_verifier": wanted["verifier"],
        }
        headers = {}
        methods = provider.get("token_endpoint_auth_methods_supported", ["client_secret_basic"])
        if "client_secret_basic" in methods:
            pair = f"{quote(settings.client_id, safe='')}:{quote(settings.client_secret, safe='')}"
            headers["Authorization"] = f"Basic {base64.b64encode(pair.encode()).decode()}"
        else:
            data |= {"client_id": settings.client_id, "client_secret": settings.client_secret}
        answer = await _fetch("POST", provider["token_endpoint"], data=data, headers=headers)
        keys = await _fetch("GET", provider["jwks_uri"])
        try:
            claims = _check_id_token(
                str(answer.get("id_token")), keys, provider["issuer"], settings.client_id
            )
        except jwt.PyJWTError as error:
            raise _ProviderError(f"its proof of identity is not valid: {error}") from error
        if not _same(claims.get("nonce"), wanted["nonce"]):
            raise _ProviderError("its proof of identity is for another sign-in")

        # An address that nobody checked could be anyone's, so it counts as none.
        verified = claims.get("email_verified") in (True, "true")
        email = str(claims.get("email", "")).lower() if verified else ""
        domain = email.rpartition("@")[2]
        if provider["issuer"] == "https://accounts.google.com":
            # Anyone can make a Google account with an address from elsewhere. Only "hd"
            # says that the account belongs to the organisation.
            domain = str(claims.get("hd", "")).lower()
        # Addresses change hands, so memories belong to the provider's id for the person.
        return {"user": f"{provider['issuer']}#{claims['sub']}", "email": email, "domain": domain}

    # Tokens

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        code = self._open("code", authorization_code)
        if code is None or code["app"] != _short(client.client_id):
            return None
        return AuthorizationCode(
            code=authorization_code,
            scopes=[SCOPE],
            expires_at=code["end"],
            client_id=client.client_id,
            code_challenge=code["challenge"],
            redirect_uri=AnyUrl(code["return"]),
            redirect_uri_provided_explicitly=code["explicit"],
            subject=code["user"],
        )

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        code = self._open("code", authorization_code.code)
        now = time.time()
        self._used_codes = {id: end for id, end in self._used_codes.items() if end > now}
        # Another copy of the server can't see this. There, only the app that started the
        # sign-in can use the code, for a minute, because it alone has the code verifier.
        if code is None or code["id"] in self._used_codes:
            raise TokenError("invalid_grant", "the code was used before")
        self._used_codes[code["id"]] = code["end"]
        return self._tokens(code, end=now + REFRESH_TIME)

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        token = self._open("refresh", refresh_token)
        if token is None or token["app"] != _short(client.client_id) or not self._allowed(token):
            return None
        return RefreshToken(
            token=refresh_token,
            client_id=client.client_id,
            scopes=[SCOPE],
            expires_at=int(token["end"]),
            subject=token["user"],
        )

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        token = self._open("refresh", refresh_token.token)
        if token is None:
            raise TokenError("invalid_grant", "the sign-in has ended")
        # The end stays the same, so nobody stays signed in for ever.
        return self._tokens(token, end=token["end"])

    async def load_access_token(self, token: str) -> AccessToken | None:
        found = self._open("access", token)
        if found is None or not self._allowed(found):
            return None
        return AccessToken(
            token=token,
            client_id=found["app"],
            scopes=[SCOPE],
            expires_at=int(found["end"]),
            resource=self.resource,
            subject=found["user"],
        )

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        raise NotImplementedError  # Not offered to apps, because nothing is stored.

    def _tokens(self, person: dict[str, Any], *, end: float) -> OAuthToken:
        kept = {name: person[name] for name in ("user", "email", "domain", "app")}
        lifetime = int(min(ACCESS_TIME, end - time.time()))
        return OAuthToken(
            access_token=self._seal("access", {**kept, "end": time.time() + lifetime}),
            refresh_token=self._seal("refresh", {**kept, "end": end}),
            expires_in=lifetime,
            scope=SCOPE,
        )

    def _allowed(self, person: dict[str, Any]) -> bool:
        # Checked on every request, so removing someone from the list works at once.
        return self._settings.allows(person["email"], person["domain"])


class _ProviderError(Exception):
    """The identity provider can't be used, or gave an answer that can't be trusted."""


async def _fetch(method: str, url: str, **options: Any) -> dict[str, Any]:
    try:
        async with httpx2.AsyncClient(timeout=10) as client:
            response = await client.request(method, url, **options)
            response.raise_for_status()
            answer = response.json()
    except (httpx2.HTTPError, ValueError) as error:
        raise _ProviderError(f"{url} failed: {error}") from error
    if not isinstance(answer, dict):
        raise _ProviderError(f"{url} gave an unexpected answer")
    return answer


def _check_id_token(
    token: str, keys: dict[str, Any], issuer: str, client_id: str
) -> dict[str, Any]:
    name = jwt.get_unverified_header(token).get("kid")
    known = jwt.PyJWKSet.from_dict(keys).keys
    matching = [key for key in known if key.key_id == name or (name is None and len(known) == 1)]
    if not matching:
        raise jwt.InvalidTokenError("it is signed with an unknown key")
    claims: dict[str, Any] = jwt.decode(
        token,
        matching[0],
        algorithms=ID_TOKEN_ALGORITHMS,
        audience=client_id,
        issuer=issuer,
        leeway=MINUTE,
        options={"require": ["exp", "iat", "sub", "aud", "iss"]},
    )
    return claims


def _is_private(url: str) -> bool:
    """Whether nobody on the way can read what is sent to this address."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    local = parts.hostname in ("localhost", "127.0.0.1", "::1")
    return bool(parts.hostname) and (parts.scheme == "https" or (parts.scheme == "http" and local))


def _short(client_id: str) -> str:
    return hashlib.sha256(client_id.encode()).hexdigest()[:32]


def _same(given: object, expected: str) -> bool:
    return isinstance(given, str) and hmac.compare_digest(given.encode(), expected.encode())


def _redirect(url: str) -> Response:
    return RedirectResponse(url, status_code=303, headers=PAGE_HEADERS)


PAGE_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    # No form-action: Chrome would also apply it to the way on to the identity provider.
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
    "frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
}

PAGE = """\
<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>{title}</title>
<style>
:root {{ color-scheme: light dark }}
body {{ font: 1.05rem/1.5 system-ui, sans-serif; max-width: 28rem; margin: 15vh auto; padding: 0 1rem }}
div {{ margin: 1rem 0 }}
b {{ overflow-wrap: anywhere }}
button {{ font: inherit; padding: .6rem 1.2rem; cursor: pointer }}
</style>
<h1>{title}</h1>
{body}
</html>
"""


def _page(title: str, *parts: str, status: int = 200) -> Response:
    """A page for the person. The parts are HTML, so escape what comes from outside."""
    body = "\n".join(f"<div>{part}</div>" for part in parts)
    return HTMLResponse(PAGE.format(title=title, body=body), status, PAGE_HEADERS)


def _provider_failed(error: _ProviderError) -> Response:
    logger.error("The identity provider: %s", error)
    return _page(
        "The sign-in failed",
        "The service that checks who you are gave no usable answer. Try again later. The "
        "person who runs this server can find the reason in its log.",
        status=502,
    )


async def _health(request: Request) -> Response:
    return PlainTextResponse("ok")


def main(arguments: list[str] | None = None) -> None:
    """Run memorbit-server."""
    parser = argparse.ArgumentParser(
        prog="memorbit-server",
        description="Memory for claude.ai, ChatGPT and other apps, as a server that people sign "
        "in to. It is set up with MEMORBIT_ variables: "
        "https://github.com/academy51/memorbit/blob/main/docs/hosting.md",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="the address to listen on: 0.0.0.0 in a container (default: %(default)s)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=os.environ.get("PORT") or 8000,
        help="the port to listen on (PORT, default: 8000)",
    )
    options = parser.parse_args(arguments)
    try:
        settings = Settings.from_environment()
        # No default: on many hosts, files are gone after the next restart.
        place = os.environ.get("MEMORBIT_STORE")
        if not place:
            raise ValueError("set MEMORBIT_STORE to a database URL, or to a file on a lasting disk")
        embedder: Literal["local"] | None = None
        if setting := os.environ.get("MEMORBIT_EMBEDDER"):
            if setting != "local":
                raise ValueError('MEMORBIT_EMBEDDER can only be "local"')
            embedder = "local"
    except ValueError as error:
        parser.error(str(error))
    try:
        store = open_store(place)
    except (OSError, StorageError, ValueError) as error:
        sys.exit(f"memorbit-server: cannot open the memory store: {error}")
    with open_memory(store, embedder) as memory:
        uvicorn.run(
            create_app(memory, settings),
            host=options.host,
            port=options.port,
            # Addresses hold codes from the sign-in, which don't belong in a log.
            access_log=False,
        )


if __name__ == "__main__":
    main()
