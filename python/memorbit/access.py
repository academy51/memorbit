"""Ready-made access checks, for the access system that you already run.

Pass one as access to Memory or AsyncMemory. It is then asked before every call:

    memory = Memory(store, access=OpenPolicyAgent("http://localhost:8181"))

Each one is a function that gets an Access and returns True or False. A server that
can't be reached, an error or an answer that makes no sense all mean no. Nothing is
cached, so a change in your access system counts from the next call on.

They need no extra packages, except that Casbin takes an enforcer of yours.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ._models import Access

__all__ = ["Casbin", "Cerbos", "OpenFGA", "OpenPolicyAgent"]


class OpenFGA:
    """Asks an OpenFGA server, or Auth0 FGA, whether the user has a relation to the space.

    The question is whether user:sam has the relation can_read, can_write or can_delete
    to memory_space:payments. Change those names with user_type, space_type and
    relations, to use types that you already have.

    For someone's own memories it is about personal_memory:sam, and memorbit sends along
    that user:sam is its owner, so you don't have to store that.

    Ids can't hold every character in OpenFGA. The characters % # : * and spaces are
    percent-encoded, as in a URL, so write your tuples with a%3Ab for the user a:b.

    token is an API token, or a function that returns one, for tokens that expire.
    """

    def __init__(
        self,
        url: str,
        store_id: str,
        *,
        model_id: str | None = None,
        token: str | Callable[[], str] | None = None,
        user_type: str = "user",
        space_type: str = "memory_space",
        personal_type: str = "personal_memory",
        relations: Mapping[str, str] | None = None,
        timeout: float = 5,
    ) -> None:
        self._server = _Server(
            f"{url.rstrip('/')}/stores/{quote(store_id, safe='')}/check", token, timeout
        )
        self._model_id = model_id
        self._user_type = user_type
        self._space_type = space_type
        self._personal_type = personal_type
        self._relations = relations or {
            "read": "can_read",
            "write": "can_write",
            "delete": "can_delete",
        }

    def __call__(self, access: Access) -> bool:
        user = f"{self._user_type}:{_openfga_id(access.user_id)}"
        question: dict[str, Any] = {}
        if self._model_id is not None:
            question["authorization_model_id"] = self._model_id
        if access.space is None:
            thing = f"{self._personal_type}:{_openfga_id(access.user_id)}"
            owner = {"user": user, "relation": "owner", "object": thing}
            question["contextual_tuples"] = {"tuple_keys": [owner]}
        else:
            thing = f"{self._space_type}:{_openfga_id(access.space)}"
        relation = self._relations[access.action]
        question["tuple_key"] = {"user": user, "relation": relation, "object": thing}
        return self._server.ask(question).get("allowed") is True


class Cerbos:
    """Asks a Cerbos server whether the user may do the action to a memory resource.

    The resource has the kind "memory" and the attributes space, or owner for someone's
    own memories, and agent_id if there is one. The actions are read, write and delete.

    principal is a function from a user id to what your policies need to know about that
    user, such as {"roles": ["employee"], "attr": {"teams": ["payments"]}}. Take that
    from your own user database. Without it, everyone has only the role "user".
    """

    def __init__(
        self,
        url: str,
        *,
        principal: Callable[[str], Mapping[str, Any]] | None = None,
        timeout: float = 5,
    ) -> None:
        self._server = _Server(f"{url.rstrip('/')}/api/check/resources", None, timeout)
        self._principal = principal or (lambda user_id: {"roles": ["user"]})

    def __call__(self, access: Access) -> bool:
        about = {"space": access.space} if access.space is not None else {"owner": access.user_id}
        if access.agent_id is not None:
            about["agent_id"] = access.agent_id
        question = {
            "principal": {**self._principal(access.user_id), "id": access.user_id},
            "resources": [
                {
                    "resource": {"kind": "memory", "id": _thing(access), "attr": about},
                    "actions": [access.action],
                }
            ],
        }
        [result] = self._server.ask(question)["results"]
        return bool(result["actions"][access.action] == "EFFECT_ALLOW")


class OpenPolicyAgent:
    """Asks an Open Policy Agent server for the value of a rule, which must be true.

    The rule is memorbit.allow. For another one, pass its path, such as "app/memory/allow".
    It gets the user_id, action, space and agent_id as input. For someone's own memories,
    space is null.

    token is for a server that asks for one, or a function that returns it.
    """

    def __init__(
        self,
        url: str,
        *,
        path: str = "memorbit/allow",
        token: str | Callable[[], str] | None = None,
        timeout: float = 5,
    ) -> None:
        self._server = _Server(f"{url.rstrip('/')}/v1/data/{path.strip('/')}", token, timeout)

    def __call__(self, access: Access) -> bool:
        # No result at all means that no rule applies.
        return self._server.ask({"input": asdict(access)}).get("result") is True


class Casbin:
    """Asks a Casbin enforcer in this process.

    enforcer is a casbin.Enforcer, or a casbin.SyncedEnforcer if your app changes the
    policy while it runs. It gets three values: "user:sam", "space:payments" (or
    "user:sam" for that user's own memories) and the action: read, write or delete.

    The prefixes keep a user who is called "admin" apart from a role with that name. If
    your policy uses other names, or a domain, pass request, a function from an Access
    to the values for your model.
    """

    def __init__(
        self, enforcer: Any, *, request: Callable[[Access], tuple[Any, ...]] | None = None
    ) -> None:
        self._enforcer = enforcer
        self._request = request or (
            lambda access: (f"user:{access.user_id}", _thing(access), access.action)
        )

    def __call__(self, access: Access) -> bool:
        return self._enforcer.enforce(*self._request(access)) is True


def _thing(access: Access) -> str:
    return f"user:{access.user_id}" if access.space is None else f"space:{access.space}"


def _openfga_id(id: str) -> str:
    # "#" would name a group, and "*" everyone.
    return re.sub(r"[%#:*\s]", lambda found: quote(found[0], safe=""), id)


class _NoRedirects(HTTPRedirectHandler):
    """An answer from somewhere else doesn't count, and must not get the token."""

    def redirect_request(self, *_: object) -> None:
        return None


class _Server:
    def __init__(self, url: str, token: str | Callable[[], str] | None, timeout: float) -> None:
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"the address must start with http:// or https://, not {url!r}")
        self._url = url
        self._token = token
        self._timeout = timeout
        self._opener = build_opener(_NoRedirects)

    def ask(self, question: Mapping[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        token = self._token() if callable(self._token) else self._token
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(self._url, json.dumps(question).encode(), headers, method="POST")
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                answer = json.load(response)
        except HTTPError as error:
            with error:
                reason = error.read(500).decode(errors="replace")
            raise RuntimeError(f"{self._url} answered {error.code}: {reason}") from None
        if not isinstance(answer, dict):
            raise TypeError(f"{self._url} gave an answer that is not an object")
        return answer
