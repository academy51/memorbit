"""Two agents that share some memories of a user and keep others apart. Needs no API key.

python examples/two_agents.py
"""

from memorbit import Memory


def main() -> None:
    memory = Memory()
    # Without an agent_id, all of the user's agents know it.
    memory.add("Prefers short answers", user_id="sam")
    # With one, only that agent does.
    memory.add("Asked for a refund, short on money", user_id="sam", agent_id="billing")
    memory.add("Is training for a short triathlon", user_id="sam", agent_id="coach")

    for agent in ("billing", "coach"):
        found = memory.search("short", user_id="sam", agent_id=agent)
        print(f"{agent}:", sorted(r.record.text for r in found))

    # One agent's memories can go without touching the rest.
    memory.forget_agent(user_id="sam", agent_id="billing")
    print("billing now:", [r.text for r in memory.recent(user_id="sam", agent_id="billing")])


if __name__ == "__main__":
    main()
