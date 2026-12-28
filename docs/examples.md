# Examples

Each one is a complete program. Get them all with the repository:

```sh
git clone https://github.com/academy51/memorbit
cd memorbit
```

## Without an API key

| Run | What it shows |
| --- | --- |
| [facts_that_change.py](https://github.com/academy51/memorbit/blob/main/examples/facts_that_change.py) | a fact that is replaced, its history, and one that expires |
| [two_agents.py](https://github.com/academy51/memorbit/blob/main/examples/two_agents.py) | what two agents share about a user, and what each keeps to itself |
| [shared_memory.py](https://github.com/academy51/memorbit/blob/main/examples/shared_memory.py) | a team that shares memories, with your own function deciding who may do what |
| [chat_agent.py](https://github.com/academy51/memorbit/blob/main/examples/chat_agent.py) | a chat agent that remembers you between runs |
| [search_by_meaning.py](https://github.com/academy51/memorbit/blob/main/examples/search_by_meaning.py) | finding "loves sushi" from "dinner", with a small free model on your computer |
| [custom_store.py](https://github.com/academy51/memorbit/blob/main/examples/custom_store.py) | a store of your own, written in Python |

## With a language model

| Run | What it shows |
| --- | --- |
| [learn_from_chat.py](https://github.com/academy51/memorbit/blob/main/examples/learn_from_chat.py) | a model picks out facts, and memorbit refuses the ones without proof |
| [web_api.py](https://github.com/academy51/memorbit/blob/main/examples/web_api.py) | a FastAPI service that keeps memories for signed-in users |

## With an agent framework

[Agent frameworks](frameworks.md) has a table with an example for each of ten frameworks.
All of them have the same shape: an `ask` function that holds one new conversation, so you
can compare the frameworks side by side.

## Facts that change

```python
--8<-- "examples/facts_that_change.py"
```

## Two agents, one user

```python
--8<-- "examples/two_agents.py"
```

## Learning from a conversation

```python
--8<-- "examples/learn_from_chat.py"
```

The test suite runs every example, so they keep working. In those tests a scripted
stand-in answers in place of a language model.
