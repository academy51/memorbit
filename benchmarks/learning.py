"""Measure how well `learn` works with your model, on 44 made-up chats.

    python benchmarks/learning.py --url http://localhost:8080/v1 --model NAME

It talks to any server with an OpenAI-style chat API. If that needs a key, put it in
OPENAI_API_KEY. See benchmarks/README.md for what the numbers mean.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from memorbit import Memory, ModelError, Record

CHATS = Path(__file__).with_name("learning_chats.json")
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure how well learn works with a model.")
    parser.add_argument("--url", default="https://api.openai.com/v1", help="base URL of the API")
    parser.add_argument("--model", required=True)
    parser.add_argument("--set", choices=["dev", "test"], help="only these chats (default: all)")
    parser.add_argument("--only", help="only chats whose id contains this")
    parser.add_argument("--parallel", type=int, default=1, help="chats at once")
    parser.add_argument("--options", default="{}", help="more fields of the request, as JSON")
    parser.add_argument("--output", type=Path, help="save every answer and score here")
    options = parser.parse_args()

    ask = chat_model(options.url, options.model, json.loads(options.options))
    chats = [
        chat
        for chat in json.loads(CHATS.read_text("utf-8"))["chats"]
        if options.set in (None, chat["set"]) and (options.only or "") in chat["id"]
    ]
    with ThreadPoolExecutor(options.parallel) as threads:
        results = []
        for done in as_completed([threads.submit(run, chat, ask) for chat in chats]):
            results.append(done.result())
            print(describe(results[-1]), flush=True)
    for name in ("dev", "test"):
        if some := [result for result in results if result["set"] == name]:
            print(f"\n{name}: {json.dumps(summary(some))}")
    if options.output:
        text = json.dumps({"model": options.model, "results": results}, ensure_ascii=False, indent=1)
        options.output.write_text(text + "\n", "utf-8")


def chat_model(url: str, name: str, more: dict[str, Any]) -> Callable[[str], str]:
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"

    def ask(prompt: str) -> str:
        body = {"model": name, "messages": [{"role": "user", "content": prompt}], **more}
        request = urllib.request.Request(
            f"{url.rstrip('/')}/chat/completions", json.dumps(body).encode(), headers
        )
        with urllib.request.urlopen(request, timeout=900) as response:
            return json.load(response)["choices"][0]["message"]["content"] or ""

    return ask


def run(chat: dict[str, Any], ask: Callable[[str], str]) -> dict[str, Any]:
    """Learn from one chat and compare the memories with what should be there."""
    today = datetime.now(timezone.utc).date()
    answers: list[str] = []

    def model(prompt: str) -> str:
        answers.append(ask(prompt))
        return answers[-1]

    memory = Memory(model=model)
    for text in chat["memories"]:
        memory.add(text, user_id="u")
    messages = [
        {**message, "content": fill_dates(message["content"], today)}
        for message in chat["messages"]
    ]
    start = time.monotonic()
    error, skipped = None, []
    try:
        skipped = [[s.text, s.reason] for s in memory.learn(messages, user_id="u").skipped]
    except (ModelError, OSError) as problem:  # OSError if the server fails.
        error = f"{type(problem).__name__}: {problem}"
    seconds = round(time.monotonic() - start, 1)

    records = memory.recent(user_id="u")
    texts = [record.text for record in records]
    wanted: list[tuple[str, list[Record]]] = []
    wrong_end = []
    for fact in chat["facts"]:
        found = [record for record in records if says(record.text, fact["terms"])]
        wanted.append((" ".join(fact["terms"]), found))
        ends = {record.expires_at and record.expires_at.date() for record in found}
        # "any" is for a fact that may or may not have an end.
        if found and fact.get("ends") != "any" and last_day_after(fact.get("ends"), today) not in ends:
            wrong_end.append(" ".join(fact["terms"]))
    matched = {record.id for _, found in wanted for record in found}
    return {
        "id": chat["id"],
        "set": chat["set"],
        "seconds": seconds,
        "calls": len(answers),
        "error": error,
        "wanted": len(wanted),
        "missed": [terms for terms, found in wanted if not found],
        "wrong_end": wrong_end,
        "junk": [t for t in texts if any(says(t, [bad]) for bad in chat["never"])],
        "outdated": [text for text in chat["gone"] if text in texts],
        "lost": [text for text in chat["kept"] if not any(says(t, text.split()) for t in texts)],
        "others": [r.text for r in records if r.id not in matched and r.text not in chat["memories"]],
        "saved": [[r.text, r.expires_at and r.expires_at.isoformat()] for r in records],
        "skipped": skipped,
        "answers": answers,
    }


def says(text: str, terms: list[str]) -> bool:
    """Whether every term is in the text. Terms are whole words or starts of words."""
    return all(re.search(rf"(?<!\w)(?:{term})", text, re.IGNORECASE) or _inside(text, term) for term in terms)


def _inside(text: str, term: str) -> bool:
    # Chinese and Japanese have no spaces between words.
    return any(not one.isascii() and one in text for one in term.split("|"))


def fill_dates(text: str, today: date) -> str:
    """Turn {+6} into the date in six days."""
    def day(match: re.Match[str]) -> str:
        then = today + timedelta(days=int(match[1]))
        return f"{then.day} {then:%B}"

    return re.sub(r"\{\+(\d+)\}", day, text)


def last_day_after(ends: int | str | None, today: date) -> date | None:
    """The day on which a fact expires: the one after its last day."""
    if ends is None:
        return None
    days = ends if isinstance(ends, int) else (WEEKDAYS.index(ends) - today.weekday()) % 7
    return today + timedelta(days=days + 1)


def describe(result: dict[str, Any]) -> str:
    found = result["wanted"] - len(result["missed"])
    lines = [f"{result['id']}: {found} of {result['wanted']} in {result['seconds']} s"]
    for name in ("error", "missed", "wrong_end", "junk", "outdated", "lost", "others"):
        if result[name]:
            lines.append(f"  {name}: {result[name]}")
    return "\n".join(lines)


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    def count(name: str) -> int:
        return sum(len(result[name]) for result in results)

    wanted = sum(result["wanted"] for result in results)
    return {
        "chats": len(results),
        "facts": wanted,
        "found": wanted - count("missed"),
        "wrong_end": count("wrong_end"),
        "junk": count("junk"),
        "outdated": count("outdated"),
        "lost": count("lost"),
        "others": count("others"),
        "failed": sum(result["error"] is not None for result in results),
        "seconds_per_chat": round(sum(r["seconds"] for r in results) / len(results), 1),
    }


if __name__ == "__main__":
    main()
