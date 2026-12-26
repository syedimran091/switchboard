"""Six made-up companies that share one model and disagree about everything.

Each company turns the same kind of support message into its own record: its own
field names, queue codes, reference format and priority rule. None of this is in
the prompt, so the base model cannot know it. That is the case for a fine-tune:
private rules that would otherwise have to be repeated in every prompt.

The data is synthetic. That keeps the answer checkable by exact match and keeps
real customer messages out of a public repo.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

SYSTEM = (
    "You process customer support messages for an online store. Read the message, find the order "
    "number, the product, the amount paid and the kind of problem, then reply with one JSON record "
    "in the format this store uses. Reply with the JSON record only."
)

NAMES = """Aarav Meera Kabir Ananya Rohan Priya Vikram Sana Arjun Divya Farhan Ishita Karan Leela Manish Neha
Omkar Pooja Rahul Sneha Tarun Usha Varun Zoya Aditi Bilal Chetan Deepa Gaurav Hema Imtiaz Jaya""".split()
SURNAMES = "Nair Sharma Khan Reddy Patel Iyer Das Gupta Singh Rao Mehta Joshi Bose Menon Verma Shaikh".split()
ITEMS = """blender kettle backpack lamp keyboard headset tripod heater mixer toaster monitor router charger speaker
jacket helmet drill scanner printer camera mattress bookshelf bicycle guitar suitcase microscope fan stove""".split()

# The last two wordings of every problem are kept out of adapter training and used for testing.
PROBLEMS = {
    "damaged": [
        "The {item} arrived broken.",
        "My {item} came with a big crack in it.",
        "The {item} was smashed when I opened the box.",
        "I got the {item} today and it is dented all over.",
        "There is visible damage on the {item} you sent.",
        "Opened the parcel and the {item} is in pieces.",
    ],
    "late": [
        "The {item} has still not arrived.",
        "I have been waiting two weeks for the {item}.",
        "The {item} was due last Friday and nothing came.",
        "Delivery of my {item} is badly delayed.",
        "Where is my {item}? It should be here by now.",
        "Tracking for the {item} has not moved in days.",
    ],
    "wrong": [
        "You sent the wrong {item}.",
        "This is not the {item} I ordered.",
        "I received a different {item} from the one in the picture.",
        "The {item} in the box is another model.",
        "I ordered a blue {item} and got a red one.",
        "Someone mixed up my {item} with another order.",
    ],
    "billing": [
        "I was charged twice for the {item}.",
        "The price on my card for the {item} is wrong.",
        "The invoice for the {item} does not match what I paid.",
        "There is an extra fee on the {item} bill.",
        "My card shows two payments for one {item}.",
        "Please check the {item} invoice, the total is too high.",
    ],
}
TRAIN_WORDINGS, ALL_WORDINGS = range(0, 4), range(0, 6)
TEST_WORDINGS = range(4, 6)

FRAMES = [
    "Hi, this is {name}. Order {order}. {problem} I paid {amount} rupees.",
    "{problem} My order number is {order} and it cost {amount} rupees. {name}",
    "Order {order}, {amount} rupees. {problem} Please help. Thanks, {name}",
    "Hello, {name} here. I paid {amount} rupees for order {order}. {problem}",
]


@dataclass(frozen=True)
class Ticket:
    name: str
    order: int
    item: str
    amount: int
    problem: str
    text: str


def ticket(rng: random.Random, wordings=ALL_WORDINGS) -> Ticket:
    problem, item = rng.choice(list(PROBLEMS)), rng.choice(ITEMS)
    name = f"{rng.choice(NAMES)} {rng.choice(SURNAMES)}"
    order, amount = rng.randint(10000, 99999), rng.randint(100, 9999)
    sentence = PROBLEMS[problem][rng.choice(list(wordings))].format(item=item)
    text = rng.choice(FRAMES).format(name=name, order=order, amount=amount, problem=sentence)
    return Ticket(name, order, item, amount, problem, text)


@dataclass(frozen=True)
class Tenant:
    """One company's private rules."""

    ref: str  # format of the reference field
    keys: tuple[str, str, str]  # names of the reference, queue and priority fields
    queues: dict[str, str]
    limit: int  # amounts from here on are urgent
    always: str  # this problem is urgent whatever the amount
    levels: tuple[str, str]  # (urgent, normal)

    def answer(self, t: Ticket) -> str:
        urgent = t.amount >= self.limit or t.problem == self.always
        ref, queue, level = self.keys
        record = {ref: self.ref.format(t.order), queue: self.queues[t.problem], level: self.levels[not urgent]}
        return json.dumps(record)

    def rules(self) -> str:
        """The same rules in words, for the 'just put it in the prompt' baseline."""
        ref, queue, level = self.keys
        codes = ", ".join(f"{k} = {v}" for k, v in self.queues.items())
        return (
            f'This store\'s format is {{"{ref}": ..., "{queue}": ..., "{level}": ...}}. '
            f'"{ref}" is the order number written as {self.ref.format("<order number>")}. '
            f'"{queue}" depends on the kind of problem (damaged, late, wrong item or billing): {codes}. '
            f'"{level}" is "{self.levels[0]}" if the amount paid is {self.limit} or more, or if the problem is '
            f'{self.always}. Otherwise it is "{self.levels[1]}".'
        )


def _q(damaged, late, wrong, billing):
    return dict(damaged=damaged, late=late, wrong=wrong, billing=billing)


TENANTS: dict[str, Tenant] = {
    "northwind": Tenant("NW-{}", ("ref", "queue", "prio"), _q("Q7", "Q2", "Q5", "Q9"), 5000, "damaged", ("P1", "P3")),
    "kirana": Tenant(
        "{}/KR", ("order", "desk", "level"), _q("returns", "courier", "swap", "cash"), 2000, "billing", ("high", "low")
    ),
    "medico": Tenant(
        "MD{}", ("case", "team", "urgent"), _q("quality", "supply", "pharmacy", "accounts"), 3000, "wrong", ("yes", "no")
    ),
    "voltix": Tenant("#{}", ("id", "route", "sla"), _q("RMA", "SHIP", "PICK", "FIN"), 7000, "late", ("4h", "48h")),
    "saffron": Tenant("SF.{}", ("ticket", "owner", "rank"), _q("Asha", "Ravi", "Tara", "Dev"), 4000, "billing", ("1", "2")),
    "atlas": Tenant("AT-{}-X", ("key", "bin", "flag"), _q("B4", "B1", "B3", "B2"), 6000, "damaged", ("red", "green")),
}


def neutral(t: Ticket) -> str:
    """What the tiny base model is pretrained to write: the facts, in no company's format."""
    return json.dumps({"order": t.order, "item": t.item, "amount": t.amount, "problem": t.problem})


def messages(t: Ticket, rules: str = "") -> list[dict]:
    return [{"role": "system", "content": f"{SYSTEM} {rules}".strip()}, {"role": "user", "content": t.text}]


def example(t: Ticket, answer: str) -> dict:
    return {"messages": messages(t) + [{"role": "assistant", "content": answer}]}


def train_tickets(n: int, seed: int) -> list[Ticket]:
    rng = random.Random(f"train-{seed}")
    return [ticket(rng, TRAIN_WORDINGS) for _ in range(n)]


def test_tickets(n: int, seed: int = 0) -> list[Ticket]:
    """Wordings no adapter saw in training, and fresh order numbers and amounts."""
    rng = random.Random(f"test-{seed}")
    return [ticket(rng, TEST_WORDINGS) for _ in range(n)]
