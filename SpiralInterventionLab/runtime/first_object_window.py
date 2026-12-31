"""Shadow observation before the first object. No task, edit or decode access."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Collection

from .clause_form_gate import _FIRST, assess
from .codecs import TextCodec


RULE = "first_object_v1"


@dataclass(frozen=True)
class FirstObjectWindow:
    agent: str
    verb: str
    recipient: str
    roster: tuple[tuple[str, tuple[int, ...]], ...]

    @classmethod
    def parse(cls, source: str, codec: TextCodec, *, names: Collection[str],
              objects: Collection[str], verbs: Collection[str]) -> FirstObjectWindow | None:
        """Parse public input only. A relative second clause doesn't close this slot."""
        source = " ".join(source.split())
        first = _FIRST.match(source)
        if first is None or assess(source, "")["source_second_clause_form"] == "unknown":
            return None
        agent, verb, theme, recipient = first.group("agent", "action", "theme", "recipient")
        if (agent not in names or recipient not in names or agent == recipient
                or theme not in objects or verb not in verbs):
            return None
        roster = []
        for name in sorted(names):
            ids = tuple(codec.encode(" " + name).reshape(-1).tolist())
            if not ids or codec.decode(ids) != " " + name:
                return None
            roster.append((name, ids))
        return cls(agent, verb, recipient, tuple(roster))

    def matches(self, prefix: str) -> bool:
        verb = re.escape(self.verb)
        return bool(re.fullmatch(
            rf"{re.escape(self.agent)} (?:{verb}s|(?:will|must|can|may|should) {verb})",
            prefix.lstrip()))

    def observe(self, prefix: str, raw_winner: int) -> dict | None:
        if not self.matches(prefix):
            return None
        hits = [(name, ids) for name, ids in self.roster if ids[0] == raw_winner]
        name = None
        if not hits:
            signal = "not_roster_initial"
        elif len(hits) != 1 or len(hits[0][1]) != 1:
            signal = "ambiguous_or_split"
        else:
            name = hits[0][0]
            signal = "source_recipient" if name == self.recipient else "other_roster_name"
        return {
            "window_observed": "first_object", "rule": RULE, "prefix": prefix,
            "source_recipient": self.recipient, "raw_winner": raw_winner,
            "roster_name": name, "signal": signal,
            "unsupported_reason": signal if name is None else None,
            "role_mismatch": name != self.recipient if name is not None else None,
            "production_apply_allowed": False,
        }
