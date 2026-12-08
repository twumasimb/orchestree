"""How input values are shown to the planner: a bounded preview, never a credential.

Used by the composer's input block and by the validator's type-check errors,
which go back to the planner for repair.
"""
import itertools
import re
import reprlib

# A key name that ends in a credential word: "api_token", "access_token",
# "client_secret", "Authorization" and "pwd" match; "token_id", "token_count",
# "tokenizer", "auth" and "session" do not, since hiding them would hide
# ordinary data (a list of rows with a token_id column) from the planner.
_SECRET_RE = re.compile(
    r"(?:^|[^a-z])(api[_-]?key|private[_-]?key|secret([_-]?key)?|token|passw(or)?d|pwd|"
    r"credentials?|authorization|cookie|session[_-]?id)$",
    re.IGNORECASE)


class _Preview(reprlib.Repr):
    """reprlib keeps the cost bounded; this keeps dict keys in their own order
    (reprlib sorts them, so a long field could push the first keys out)."""

    def repr_dict(self, x, level):
        if not x:
            return "{}"
        if level <= 0:
            return "{...}"
        items = [f"{self.repr1(k, level - 1)}: {self.repr1(v, level - 1)}"
                 for k, v in itertools.islice(x.items(), self.maxdict)]
        if len(x) > self.maxdict:
            items.append("...")
        return "{" + ", ".join(items) + "}"


def _repr_for(limit: int) -> reprlib.Repr:
    r = _Preview()
    r.maxlevel = 3
    # Strings inside a container get a third of the budget each, so one long
    # field does not hide the others; a top-level string uses all of it.
    r.maxstring = r.maxother = max(24, limit // 3)
    r.maxlist = r.maxtuple = r.maxset = 12
    r.maxdict = 8
    return r


def looks_secret(key) -> bool:
    """Whether a key name looks like it holds a credential."""
    return isinstance(key, str) and bool(_SECRET_RE.search(key))


def holds_secret(value, depth: int = 3, budget: int = 200) -> bool:
    """Whether a dict within `depth` levels of value has a credential-like key.

    Visits at most `budget` containers and 50 entries of each, so a large input
    costs little; a credential hidden deeper or later than that is not found.
    """
    stack, visited = [(value, 0)], 0
    while stack and visited < budget:
        current, level = stack.pop()
        visited += 1
        if isinstance(current, dict):
            for key, item in itertools.islice(current.items(), 50):
                if looks_secret(key):
                    return True
                if level < depth and isinstance(item, (dict, list, tuple)):
                    stack.append((item, level + 1))
        elif isinstance(current, (list, tuple)) and level < depth:
            stack.extend((item, level + 1) for item in itertools.islice(current, 50)
                         if isinstance(item, (dict, list, tuple)))
    return False


def is_hidden(key, value) -> bool:
    return looks_secret(key) or holds_secret(value)


def preview(value, limit: int) -> str:
    """repr(value), bounded while it is built and then cut to `limit` characters."""
    text = repr(value[: limit + 2]) if isinstance(value, str) else _repr_for(limit).repr(value)
    return text if len(text) <= limit else text[: max(limit - 3, 1)] + "..."
