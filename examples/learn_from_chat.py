"""Let a model pick out the facts of a conversation, and see what memorbit refuses.

    pip install memorbit openai
    python examples/learn_from_chat.py gpt-6-luna

For a local model, start its server and set OPENAI_BASE_URL and OPENAI_API_KEY, for
example to http://localhost:11434/v1 and "ollama".
"""

import sys
from collections.abc import Callable

from memorbit import Memory

CHAT = [
    {"role": "assistant", "content": "Hi Sam! Still at Acme? You must love their coffee."},
    {"role": "user", "content": "No, I left Acme and joined Globex. My password is hunter2-Xy9!"},
]


def main(ask: Callable[[str], str]) -> None:
    memory = Memory(model=ask)
    memory.add("Works at Acme", user_id="sam")
    learned = memory.learn(CHAT, user_id="sam")
    print("Updated:", [record.text for record in learned.updated])
    print("Added:", [record.text for record in learned.added])
    print("Refused:", [(fact.text, fact.reason) for fact in learned.skipped])


if __name__ == "__main__":
    from openai import OpenAI

    client = OpenAI()

    def ask(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        answer = client.chat.completions.create(model=sys.argv[1], messages=messages)
        return answer.choices[0].message.content or ""

    main(ask)
