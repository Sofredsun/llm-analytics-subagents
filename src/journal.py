import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

SENSITIVE_KEY = re.compile(
    r"authorization|cookie|password|passwd|secret|credential|api[-_ ]?key|"
    r"(?:^|[-_ ])token(?:s|$|[-_ ])|(?:access|refresh|subscription)token",
    re.IGNORECASE,
)
INLINE_SECRET = re.compile(
    r"""\b(?:bearer|basic)\s+[^\s,;'"]+|"""
    r"""\b(?:[\w-]*token|api[-_ ]?key|password|secret)\s*[:=]\s*["']?[^\s,;&"'<>]+|"""
    r"""(?<=://)[^\s/@]+@""",
    re.IGNORECASE,
)


class Journal:
    def __init__(
        self, directory: Path, secrets: tuple[str, ...], *, on_event: Callable[[dict], None] | None = None,
    ):
        self.directory = directory
        self.secrets = tuple(sorted(set(filter(None, secrets)), key=len, reverse=True))
        self.on_event = on_event
        with (directory / "delegation.jsonl").open("x", encoding="utf-8"):
            pass

    def _clean_text(self, value: str) -> str:
        for secret in self.secrets:
            value = value.replace(secret, "[redacted]")
        return INLINE_SECRET.sub("[redacted]", value)

    def _clean(self, value):
        if isinstance(value, dict):
            return {
                self._clean_text(key): self._clean(item)
                for key, item in value.items() if not SENSITIVE_KEY.search(key)
            }
        if isinstance(value, list):
            return [self._clean(item) for item in value]
        if isinstance(value, str):
            return self._clean_text(value)
        return value

    def record(self, event: str, parent_id: str, child_id: str | None = None, **details) -> None:
        payload = self._clean({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": event, "parent_id": parent_id, "child_id": child_id, **details,
        })
        with (self.directory / "delegation.jsonl").open("a", encoding="utf-8") as target:
            target.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        if self.on_event is not None:
            self.on_event(payload)

    def save_result(self, result: dict) -> None:
        (self.directory / "result.json").write_text(
            json.dumps(self._clean(result), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
