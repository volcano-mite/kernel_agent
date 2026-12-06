"""Opt-in, user-local API key storage for Codex experiments."""

import getpass
import os
import stat
import sys
import tempfile
from pathlib import Path


KEY_FILE = Path.home() / ".config" / "kernel-agent" / "codex-api-key"


def codex_api_key() -> str:
    for name in ("CODEX_API_KEY", "OPENAI_API_KEY"):
        if key := os.environ.get(name, "").strip():
            return key

    # A stored OpenAI key is only for the official endpoint.
    if os.environ.get("OPENAI_BASE_URL", "").rstrip("/") not in ("", "https://api.openai.com/v1"):
        return ""
    try:
        fd = os.open(KEY_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return ""
    with os.fdopen(fd, encoding="utf-8") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError(f"Expected a private file owned by your user: {KEY_FILE}")
        return stream.read().strip()


def save_key() -> None:
    if not sys.stdin.isatty():
        raise ValueError("Run this command in an interactive terminal")
    key = getpass.getpass("OpenAI API key: ").strip()
    if not key or any(char.isspace() for char in key):
        raise ValueError("Enter a nonempty API key without whitespace")

    directory = KEY_FILE.parent
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError(f"Expected a private directory owned by your user: {directory}")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
        path = Path(stream.name)
        try:
            stream.write(key + "\n")
            stream.close()
            path.replace(KEY_FILE)
        finally:
            path.unlink(missing_ok=True)


def main() -> int:
    try:
        save_key()
    except (EOFError, OSError, ValueError) as error:
        print(f"Kernel Agent: {error}", file=sys.stderr)
        return 1
    print(f"Saved the Codex experiment key to {KEY_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
