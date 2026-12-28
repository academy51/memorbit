"""A team that shares memories, with your own function deciding who may do what. Needs no
API key.

python examples/shared_memory.py
"""

from memorbit import Access, AccessDenied, Memory

# In a real app this is your user database or your access system.
ROLES = {("ann", "payments"): "editor", ("sam", "payments"): "member"}
MAY = {"editor": {"read", "write", "delete"}, "member": {"read"}}


def may(access: Access) -> bool:
    if access.space is None:
        return True  # Everyone may use their own memories.
    role = ROLES.get((access.user_id, access.space), "")
    return access.action in MAY.get(role, set())


def main() -> None:
    memory = Memory(access=may)
    memory.add("The payments team deploys on Tuesdays", user_id="ann", space="payments")
    memory.add("Prefers short answers", user_id="sam")

    for result in memory.search("When do we deploy?", user_id="sam", space="payments"):
        print("Sam finds:", result.record.text)
    print("Sam's own:", [r.text for r in memory.recent(user_id="sam")])

    try:
        memory.add("The payments team deploys daily", user_id="sam", space="payments")
    except AccessDenied as error:
        print("Refused:", error)
    try:
        memory.search("When do they deploy?", user_id="eve", space="payments")
    except AccessDenied as error:
        print("Refused:", error)


if __name__ == "__main__":
    main()
