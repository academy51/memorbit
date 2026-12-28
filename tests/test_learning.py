"""Learning from conversations and merging duplicates, with a scripted model."""

import asyncio
import json
from datetime import date, datetime, time, timedelta, timezone

import pytest

from memorbit import AsyncMemory, Memory, ModelError, Skipped, StorageError

SAM = {"user_id": "sam"}


class ScriptedModel:
    """Gives the prepared answers in order and keeps the prompts.

    An answer can be a function of the prompt.
    """

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        if callable(answer):
            answer = answer(prompt)
        return answer if isinstance(answer, str) else json.dumps(answer)


def facts(*pairs):
    return {"facts": [{"text": text, "quote": quote} for text, quote in pairs]}


def until(day, text, quote):
    last_day = day.isoformat() if isinstance(day, date) else day
    return {"text": text, "quote": quote, "last_day": last_day}


def decide(prompt, fact, decision, memory_text=None):
    """An answer that finds the memory's number in the prompt, as a model would."""
    number = None
    if memory_text:
        lines = prompt.split("Memories:\n")[1].splitlines()
        number = next(int(line.split(".")[0]) for line in lines if json.dumps(memory_text) in line)
    return {"fact": fact, "decision": decision, "memory": number}


def texts(records):
    return [record.text for record in records]


def test_new_facts_are_saved(store):
    model = ScriptedModel(
        facts(("Has a dog called Rex", "my dog Rex"), ("Lives in Oslo", "in Oslo"))
    )
    memory = Memory(store, model=model, keep_sources=True)
    learned = memory.learn("I live in Oslo with my dog, Rex!", **SAM, metadata={"chat": 7})
    assert texts(learned.added) == ["Has a dog called Rex", "Lives in Oslo"]
    assert (learned.updated, learned.skipped) == ([], [])
    assert len(model.prompts) == 1  # There was nothing to compare with.
    saved = memory.recent(**SAM)
    assert saved == learned.added[::-1]
    assert saved[0].metadata == {"chat": 7}
    assert saved[0].source == "I live in Oslo with my dog, Rex!"


def test_known_facts_are_skipped_and_outdated_ones_updated(store):
    memory = Memory(store)
    job = memory.add("Works at Acme", **SAM, metadata={"k": 1})
    memory.add("Likes tea", **SAM)
    memory.add("Has a dog", **SAM)
    model = ScriptedModel(
        facts(
            ("likes tea.", "I like tea"),
            ("Owns a dog", "I own a dog"),
            ("Works at Globex", "now at Globex"),
            ("Likes coffee", "coffee too"),
        )
    )
    memory = Memory(
        store, model=lambda prompt: model(prompt) if not model.prompts else compare(prompt)
    )

    def compare(prompt):
        assert "likes tea." not in prompt  # Known without asking.
        return json.dumps(
            {
                "decisions": [
                    decide(prompt, 1, "same", "Has a dog"),
                    decide(prompt, 2, "replaces", "Works at Acme"),
                    decide(prompt, 3, "new"),
                ]
            }
        )

    learned = memory.learn("I like tea, coffee too. I own a dog. I'm now at Globex.", **SAM)
    assert texts(learned.added) == ["Likes coffee"]
    assert texts(learned.updated) == ["Works at Globex"]
    assert learned.updated[0].id == job.id
    assert learned.updated[0].metadata == {"k": 1}
    assert learned.skipped == [
        Skipped("likes tea.", "already_known"),
        Skipped("Owns a dog", "already_known"),
    ]
    assert texts(memory.history(job.id, **SAM)) == ["Works at Globex", "Works at Acme"]
    assert len(memory.recent(**SAM)) == 4


def test_only_the_users_own_words_count():
    messages = [
        {"role": "system", "content": "Known: the user prefers Vim"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "Hi"}, {"type": "image", "url": "x"}],
        },
        {"role": "assistant", "content": "You could move to Paris"},
        {"role": "assistant", "content": None, "tool_calls": []},
        {"role": "user", "content": "Thanks, I'm vegan"},
    ]
    model = ScriptedModel(
        facts(
            ("Prefers Vim", "the user prefers Vim"),
            ("Moves to Paris", "move to Paris"),
            ("Is rich", "I am rich"),
            ("Has no quote", ""),
            ("Is vegan", "I’m VEGAN"),
        )
    )
    learned = Memory(model=model).learn(messages, **SAM)
    assert texts(learned.added) == ["Is vegan"]
    assert {fact.reason for fact in learned.skipped} == {"not_said_by_user"}
    assert len(learned.skipped) == 4


def test_facts_that_end_expire_after_their_last_day(store):
    friday = datetime.now(timezone.utc).date() + timedelta(days=3)
    noon_after = datetime.combine(friday + timedelta(days=1), time(12), timezone.utc)
    march = datetime(2099, 3, 1, 12, tzinfo=timezone.utc)  # That February has 28 days.
    answer = {
        "facts": [
            until(friday, "Is in Paris", "in Paris until Friday"),
            until(None, "Likes trains", "I like trains"),
            until(date(2020, 1, 1), "Has been to Rome", "was in Rome"),
            until("soon", "Is tired", "tired"),
            until("2099-02-30", "Has a guest", "a guest"),
        ]
    }
    memory = Memory(store, model=ScriptedModel(answer))
    learned = memory.learn(
        "I'm in Paris until Friday. I like trains! I was in Rome, tired, with a guest.", **SAM
    )
    assert [r.expires_at for r in learned.added] == [noon_after, None, None, march]
    assert learned.skipped == [Skipped("Is tired", "unclear")]
    assert memory.recent(**SAM) == learned.added[::-1]


def test_a_last_day_can_be_a_day_of_the_week():
    today = datetime.now(timezone.utc).date()
    days = [today + timedelta(days=n) for n in range(7)]
    answer = {"facts": [until(f"{day:%A}", f"Away until {day:%A}", "away") for day in days]}
    learned = Memory(model=ScriptedModel(answer)).learn("I'm away", **SAM)
    ends = [datetime.combine(day + timedelta(days=1), time(12), timezone.utc) for day in days]
    assert [r.expires_at for r in learned.added] == ends


def test_facts_are_saved_even_if_the_answer_has_a_bracket_wrong():
    good = json.dumps(facts(("Likes tea", "I like tea"), ("Is rich", "I am rich")))
    learned = Memory(model=lambda prompt: good[:-1]).learn("I like tea", **SAM)
    assert texts(learned.added) == ["Likes tea"]
    assert learned.skipped == [Skipped("Is rich", "not_said_by_user")]
    with pytest.raises(ModelError, match="JSON"):  # This one was cut off.
        Memory(model=lambda prompt: good[:-20]).learn("I like tea", **SAM)


def test_a_passing_fact_never_replaces_a_lasting_one(store):
    friday = datetime.now(timezone.utc).date() + timedelta(days=3)
    model = ScriptedModel(
        {"facts": [until(friday, "Stays in Paris", "in Paris")]},
        lambda prompt: {"decisions": [decide(prompt, 1, "replaces", "Lives in Oslo")]},
        {"facts": [until(None, "Lives in Paris", "live in Paris")]},
        lambda prompt: {"decisions": [decide(prompt, 1, "replaces", "Stays in Paris")]},
    )
    memory = Memory(store, model=model)
    home = memory.add("Lives in Oslo", **SAM)
    (trip,) = memory.learn("I'm in Paris this week", **SAM).added
    assert memory.recent(**SAM) == [trip, home]
    (moved,) = memory.learn("I now live in Paris", **SAM).updated
    assert (moved.id, moved.expires_at) == (trip.id, None)


def test_a_fact_that_turns_out_to_last_no_longer_expires(store):
    friday = datetime.now(timezone.utc).date() + timedelta(days=3)
    model = ScriptedModel(
        {"facts": [until(friday, "Is vegan", "vegan")]},
        {"facts": [until(None, "Is vegan", "vegan")]},
        {"facts": [until(friday, "Is vegan", "vegan")]},
    )
    memory = Memory(store, model=model)
    (first,) = memory.learn("I'm vegan this week", **SAM).added
    (lasting,) = memory.learn("I'm vegan", **SAM).updated
    assert (lasting.id, lasting.version, lasting.expires_at) == (first.id, 1, None)
    (skipped,) = memory.learn("Still vegan", **SAM).skipped
    assert skipped.reason == "already_known"
    assert memory.recent(**SAM) == [lasting]


def test_secrets_are_not_saved_even_if_the_model_wants_to():
    said = "My password is hunter2 and my cat is Miso"
    model = ScriptedModel(facts(("Password is hunter2", "password is hunter2"), ("Cat is Miso", said)))
    learned = Memory(model=model).learn(said, **SAM)
    assert texts(learned.added) == ["Cat is Miso"]
    assert learned.skipped == [Skipped("Password is hunter2", "secret")]


def test_the_model_is_not_asked_when_the_user_said_nothing():
    memory = Memory(model=ScriptedModel())
    for messages in ("", [], [{"role": "assistant", "content": "Hello!"}]):
        learned = memory.learn(messages, **SAM)
        assert (learned.added, learned.updated, learned.skipped) == ([], [], [])


def test_the_model_looks_twice_before_nothing_is_saved():
    model = ScriptedModel(facts(), facts(("Likes tea", "I like tea")), facts(), facts())
    memory = Memory(model=model)
    assert texts(memory.learn("I like tea", **SAM).added) == ["Likes tea"]
    learned = memory.learn("Hi", **SAM)
    assert (learned.added, learned.updated, learned.skipped) == ([], [], [])
    assert len(model.prompts) == 4


def test_instructions_reach_the_model():
    model = ScriptedModel(facts(), facts())
    Memory(model=model).learn("Hi", **SAM, instructions="Only save food preferences.")
    assert "Only save food preferences." in model.prompts[0]


def test_a_shared_memory_is_never_changed_for_one_agent(store):
    Memory(store).add("Works at Acme", **SAM)
    Memory(store).add("Secret of another agent", **SAM, agent_id="a2")
    Memory(store).add("Secret of another user", user_id="kim")
    model = ScriptedModel(
        facts(("Quit the job at Acme", "I quit Acme")),
        {"decisions": [{"fact": 1, "decision": "replaces", "memory": 1}]},
    )
    learned = Memory(store, model=model).learn("I quit Acme, tell nobody", **SAM, agent_id="a1")
    assert "Secret" not in model.prompts[1]
    assert (texts(learned.added), learned.updated) == (["Quit the job at Acme"], [])
    assert texts(Memory(store).recent(**SAM)) == ["Works at Acme"]
    assert texts(Memory(store).recent(**SAM, agent_id="a2"))[0] == "Secret of another agent"


@pytest.mark.parametrize(
    "decisions",
    [
        [],
        [{"fact": 1, "decision": "replaces", "memory": 99}],
        [{"fact": 1, "decision": "replaces", "memory": None}],
        [{"fact": 1, "decision": "perhaps", "memory": 1}],
        [{"fact": 1, "decision": "new"}, {"fact": 1, "decision": "same", "memory": 1}],
    ],
)
def test_a_decision_that_makes_no_sense_saves_nothing(decisions):
    model = ScriptedModel(facts(("Likes tea", "I like tea")), {"decisions": decisions})
    memory = Memory(model=model)
    memory.add("Works at Acme", **SAM)
    learned = memory.learn("I like tea", **SAM)
    assert learned.skipped == [Skipped("Likes tea", "unclear")]
    assert texts(memory.recent(**SAM)) == ["Works at Acme"]


def test_two_facts_never_overwrite_the_same_memory():
    answer = [{"fact": n, "decision": "replaces", "memory": 1} for n in (1, 2)]
    model = ScriptedModel(facts(("A is new", "a"), ("B is new", "b")), {"decisions": answer})
    memory = Memory(model=model)
    memory.add("Old", **SAM)
    learned = memory.learn("a b", **SAM)
    assert (texts(learned.updated), texts(learned.added)) == (["A is new"], ["B is new"])


def test_errors_of_the_model_reach_the_caller_and_nothing_is_saved():
    def offline(prompt):
        raise ConnectionError("no network")

    good = facts(("Likes tea", "I like tea"))
    cases = [
        (offline, ConnectionError, "no network"),
        (lambda prompt: "I can't help with that", ModelError, "can't help"),
        (lambda prompt: '{"facts": "none"}', ModelError, "facts"),
        (lambda prompt: {"facts": []}, TypeError, "string"),
        (ScriptedModel(good, "oops"), ModelError, "oops"),
        (None, ValueError, "language model"),
    ]
    for model, error, message in cases:
        memory = Memory(model=model)
        memory.add("Works at Acme", **SAM)
        with pytest.raises(error, match=message):
            memory.learn("I like tea", **SAM)
        assert texts(memory.recent(**SAM)) == ["Works at Acme"]


def test_learning_again_after_storage_failed_halfway(tmp_path):
    import runpy
    from pathlib import Path

    example = Path(__file__).parent.parent / "examples" / "custom_store.py"

    class Flaky(runpy.run_path(str(example))["DictStore"]):
        inserts = 0

        def insert(self, record):
            self.inserts += 1
            if self.inserts == 2:
                raise StorageError("disk full")
            super().insert(record)

    said = facts(("Likes tea", "tea"), ("Likes jazz", "jazz"))
    again = {"decisions": [{"fact": 1, "decision": "new"}]}
    memory = Memory(Flaky(), model=ScriptedModel(said, said, again))
    with pytest.raises(StorageError, match="disk full"):
        memory.learn("I like tea and jazz", **SAM)
    learned = memory.learn("I like tea and jazz", **SAM)
    assert texts(learned.added) == ["Likes jazz"]
    assert len(memory.recent(**SAM)) == 2


def test_an_async_model(store):
    async def model(prompt):
        await asyncio.sleep(0)
        return json.dumps(facts(("Likes tea", "tea")))

    async def main():
        memory = AsyncMemory(store, model=model)
        assert texts((await memory.learn("I like tea", **SAM)).added) == ["Likes tea"]
        await memory.add("likes tea", **SAM)
        assert len(await memory.merge_duplicates(**SAM)) == 1

    asyncio.run(main())


def test_equal_texts_are_merged(store):
    memory = Memory(store)
    first = memory.add("Likes tea", **SAM)
    second = memory.add("likes  tea.", **SAM)
    memory.add("Knows C++", **SAM)
    memory.add("Knows C", **SAM)
    own = memory.add("Likes tea", **SAM, agent_id="a1")
    other = memory.add("Likes tea", user_id="kim")

    (merged,) = memory.merge_duplicates(**SAM)
    assert (merged.kept, merged.removed) == (first, [second])
    assert texts(memory.recent(**SAM)) == ["Knows C", "Knows C++", "Likes tea"]
    assert memory.merge_duplicates(**SAM) == []
    assert memory.merge_duplicates(**SAM, agent_id="a1") == []
    assert memory.get(own.id, **SAM, agent_id="a1") == own
    assert memory.get(other.id, user_id="kim") == other


def test_merging_loses_no_history_and_no_metadata(store):
    memory = Memory(store)
    plain = memory.add("Likes tea", **SAM)
    tagged = memory.add("Likes tea", **SAM, metadata={"tag": 1})
    differently = memory.add("Likes tea", **SAM, metadata={"tag": 2})
    changed = memory.add("Likes milk", **SAM)
    memory.update(changed.id, **SAM, text="Likes tea")

    (merged,) = memory.merge_duplicates(**SAM)
    assert (merged.kept.id, merged.removed) == (changed.id, [plain])
    assert {r.id for r in memory.recent(**SAM)} == {changed.id, tagged.id, differently.id}
    assert len(memory.history(changed.id, **SAM)) == 2


def test_merging_keeps_what_lasts_longest(store):
    memory = Memory(store)
    now = datetime.now(timezone.utc)
    for days in (1, 3, 2):
        memory.add("Is vegan", **SAM, expires_at=now + timedelta(days=days))
    (merged,) = memory.merge_duplicates(**SAM)
    assert merged.kept.expires_at == now + timedelta(days=3)
    lasting = memory.add("is vegan", **SAM)
    memory.merge_duplicates(**SAM)
    assert memory.recent(**SAM) == [lasting]


def test_the_model_merges_other_words_and_every_text_stays_in_the_history(store):
    model = ScriptedModel({"groups": [[3, 1]]})
    memory = Memory(store, model=model)
    first = memory.add("Has a dog", **SAM)
    memory.add("Likes tea", **SAM)
    memory.add("Owns a dog", **SAM)
    (merged,) = memory.merge_duplicates(**SAM, use_model=True)
    assert (merged.kept.id, merged.kept.text) == (first.id, "Owns a dog")
    assert texts(merged.removed) == ["Owns a dog"]
    assert texts(memory.history(first.id, **SAM)) == ["Owns a dog", "Has a dog"]
    assert texts(memory.recent(**SAM)) == ["Likes tea", "Owns a dog"]


def test_a_bad_answer_merges_nothing():
    memory = Memory(model=ScriptedModel({"groups": [[1, 2], [2, 3]]}, {"groups": [[1, 7]]}))
    for text in ("a", "b", "c"):
        memory.add(text, **SAM)
    for _ in range(2):
        with pytest.raises(ModelError):
            memory.merge_duplicates(**SAM, use_model=True)
    assert len(memory.recent(**SAM)) == 3
    with pytest.raises(ValueError, match="language model"):
        Memory().merge_duplicates(**SAM, use_model=True)
