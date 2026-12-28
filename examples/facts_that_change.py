"""What happens when facts change, end or must go. Needs no API key.

python examples/facts_that_change.py
"""

import time
from datetime import datetime, timedelta, timezone

from memorbit import Memory


def main() -> None:
    memory = Memory()  # in memory; pass a store to keep things
    job = memory.add("Works at Acme as a designer", user_id="sam")

    # A search finds only what is true now. The old text stays in the history.
    memory.update(job.id, user_id="sam", text="Works at Globex as a designer")
    [found] = memory.search("Sam works where?", user_id="sam")
    print("Now:", found.record.text)
    for version in memory.history(job.id, user_id="sam"):
        until = f"until {version.valid_to:%H:%M:%S}" if version.valid_to else "until now"
        print(f"  version {version.version}: {version.text}, {until}")

    # A fact with an end is no longer found after it. This one lasts a second.
    end = datetime.now(timezone.utc) + timedelta(seconds=1)
    memory.add("Is in Paris", user_id="sam", expires_at=end)
    print("Trips:", [r.record.text for r in memory.search("Paris", user_id="sam")])
    time.sleep(1.1)
    print("Later:", [r.record.text for r in memory.search("Paris", user_id="sam")])

    # Another user can't read, change or delete it, even with its id.
    print("Ann sees:", memory.get(job.id, user_id="ann"))
    print("Ann deletes:", memory.forget(job.id, user_id="ann"))

    # Forgetting removes every version. This one removes everything about Sam.
    print("Forgotten:", memory.forget_user(user_id="sam"))
    print("Left:", memory.history(job.id, user_id="sam"))


if __name__ == "__main__":
    main()
