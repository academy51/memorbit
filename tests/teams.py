"""An access check for the tests: Ann may do everything in "payments", and Sam may read."""

from memorbit import Memory

TEAM = {"space": "payments"}


def may(access):
    if access.space is None:
        return True
    actions = {"ann": ("read", "write", "delete"), "sam": ("read",)}.get(access.user_id, ())
    return access.space == "payments" and access.action in actions


def team_memory(**options):
    """A memory with one fact that the payments team shares."""
    memory = Memory(access=may, **options)
    memory.add("Deploys are on Tuesdays", user_id="ann", **TEAM)
    return memory


def shared(memory):
    return [record.text for record in memory.recent(user_id="ann", **TEAM)]


def broken(access):
    raise TimeoutError("no answer")
