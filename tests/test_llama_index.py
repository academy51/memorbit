import asyncio

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.memory import Memory as LlamaMemory

from memorbit import Memory
from memorbit.llama_index import MemorbitMemoryBlock


def scripted(*answers):
    """Return a model that gives prepared answers, and the list of what it was sent."""
    answers, seen = list(answers), []

    def reply(messages, **kwargs):
        seen.append("\n".join(str(message) for message in messages))
        answer = answers.pop(0)
        if isinstance(answer, str):
            return ChatMessage(role="assistant", content=answer)
        name, arguments = answer
        call = ToolCallBlock(tool_call_id="1", tool_name=name, tool_kwargs=arguments)
        return ChatMessage(role="assistant", blocks=[call])

    return MockFunctionCallingLLM(response_generator=reply, is_chat_model=True), seen


def say(memory, text, *answers, user_id="sam"):
    llm, seen = scripted(*answers)
    block = MemorbitMemoryBlock(memory, user_id=user_id)

    async def main():
        agent = FunctionAgent(llm=llm, tools=block.tools(), streaming=False)
        await agent.run(text, memory=LlamaMemory.from_defaults(memory_blocks=[block]))

    asyncio.run(main())
    return seen


def test_a_saved_fact_reaches_a_later_conversation():
    memory = Memory()
    say(memory, "My dog is called Rex", ("save_memory", {"text": "Has a dog called Rex"}), "Noted.")
    assert [r.text for r in memory.recent(user_id="sam")] == ["Has a dog called Rex"]
    assert "Has a dog called Rex" in say(memory, "What is my dog called?", "Rex!")[0]
    assert "Rex" not in say(memory, "What is my dog called?", "No idea.", user_id="ann")[0]


@pytest.mark.parametrize("accept", [False, True])
def test_old_messages_are_saved_only_on_request(accept):
    memory = Memory()
    block = MemorbitMemoryBlock(memory, user_id="sam", accept_short_term_memory=accept)
    old = [ChatMessage(role="user", content="Likes tea"), ChatMessage(role="assistant", content="OK")]
    for _ in range(2):
        asyncio.run(block.aput(old, from_short_term_memory=True))
    assert [r.text for r in memory.recent(user_id="sam")] == (["Likes tea"] if accept else [])


def test_two_blocks_do_not_mix_their_users():
    memory = Memory()
    memory.add("Likes tea", user_id="sam")
    question = [ChatMessage(role="user", content="tea?")]
    for user_id, expected in (("sam", True), ("ann", False)):
        block = MemorbitMemoryBlock(memory, user_id=user_id, name=user_id)
        assert ("Likes tea" in asyncio.run(block.aget(question))) == expected
