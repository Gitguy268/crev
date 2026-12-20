"""Additional task states with unambiguous routing rules. No external records."""
import random

from public_pools import SPLITS, encode, key
from storage import save


def route(domain, rng):
    if domain == "gui":
        goal, dest = rng.choice([("Download the current report", "Export"),
                                 ("Start a blank document", "New"),
                                 ("Change notification preferences", "Settings"),
                                 ("Find a previous version", "History"),
                                 ("Invite a collaborator", "Share"),
                                 ("Return to the file list", "Home")])
        buttons = rng.sample(["Export", "New", "Settings", "History", "Share", "Home"], 4)
        ids = rng.sample(range(1, 100), 4)
        locked = rng.choice([None, None, dest, rng.choice(buttons)])
        state = "Browser accessibility tree\n" + "\n".join(
            f"[{i}] button {b}" + (" disabled" if b == locked else "") for i,b in zip(ids, buttons))
        opts = [f"click {i}" for i in ids] + ["no matching enabled control"]
        label = opts[buttons.index(dest)] if dest in buttons and locked != dest else opts[-1]
        q = dict(primitive="choice", question=goal + ". Choose an enabled control if available.",
                 options=opts, target=label)
    elif domain == "streams":
        x, y = rng.sample(range(1, 99), 2)
        dx, dy = rng.choice([(1, 0), (0, 1)])
        d = rng.choice([-1, 1]) * rng.randint(1, 13)
        state = f"Grid, positive y points down. Player at ({x}, {y}). Target at ({x+d*dx}, {y+d*dy})."
        label = ("east" if d > 0 else "west") if dx else ("south" if d > 0 else "north")
        q = dict(primitive="choice", question="Which step brings the player closer to the target?",
                 options=["north", "south", "east", "west"], target=label)
    else:
        assert domain == "documents"
        if rng.randrange(2):
            due = rng.randint(100, 99999)
            paid = due + rng.choice([-100, -1, 0, 0, 1, 100])
            state = f"Invoice balance check\nDue EUR {due / 100:.2f}\nReceived EUR {paid / 100:.2f}"
            q = dict(primitive="choice", question="How should the payment be classified?",
                     options=["short", "exact", "overpaid"],
                     target="short" if paid < due else "overpaid" if paid > due else "exact")
        else:
            amount = rng.randint(10, 9999)
            verb = rng.choice(["Give away", "Buy", "Sell", "Review", "Compare", "Return"])
            item = rng.choice(["tickets", "keyboards", "lamps", "mugs", "bicycles", "books", "badges"])
            state = rng.choice(["Forum post", "Comment", "Listing"]) + f" — {verb} {amount} {item} today."
            q = dict(primitive="noul", question="A forum bans offers to buy or sell goods. Does this post violate that rule?",
                     target=verb in {"Buy", "Sell"})
    if "options" in q:
        rng.shuffle(q["options"])
    return state, q


def build():
    seen = set()
    for split in SPLITS:
        for domain in ("gui", "documents", "streams"):
            rng = random.Random("routes-v1/" + domain + "/" + split)
            data = bytearray()
            for i in range(1000 if split == "train" else 120 if split == "test" else 60):
                while True:
                    state, q = route(domain, rng)
                    digest = key(state)
                    if digest not in seen:
                        break
                seen.add(digest)
                data.extend(encode(dict(source_id="routes/" + digest, hash=digest, domain=domain,
                                        lang="en", state=state, **q)))
            save(f"datasets/processed/routes-{domain}-{split}.jsonl", data)
    assert len(seen) == 3720


if __name__ == "__main__":
    build()
