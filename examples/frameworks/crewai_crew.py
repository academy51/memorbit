"""A CrewAI crew that remembers each user.

    pip install "memorbit[crewai]"
    python examples/frameworks/crewai_crew.py openai/gpt-6-luna

CrewAI decides what to remember, with its own model calls. memorbit keeps the records,
one user at a time. CrewAI makes the embeddings, by default with OpenAI.
"""

import sys
from typing import Any

from crewai import Agent, Crew, Task
from crewai import Memory as CrewMemory

from memorbit import SQLiteStore
from memorbit.crewai import MemorbitStorage


def make_memory(store: Any, model: Any, user_id: str, **options: Any) -> CrewMemory:
    return CrewMemory(storage=MemorbitStorage(store, user_id=user_id), llm=model, **options)


def ask(memory: CrewMemory, model: Any, text: str) -> str:
    helper = Agent(role="Assistant", goal="Help the user", backstory="Friendly.", llm=model)
    task = Task(description=text, expected_output="A short answer", agent=helper)
    return str(Crew(agents=[helper], tasks=[task], memory=memory).kickoff())


if __name__ == "__main__":
    model = sys.argv[1]
    memory = make_memory(SQLiteStore("crew.db"), model, "sam")
    memory.remember("The user's dog is called Rex.")
    print(ask(memory, model, "Tell the user what their dog is called."))
