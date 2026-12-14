"""Explicit v3 harness routing. Each profile has its own model, origin and credentials."""
import os
from pathlib import Path
import stat

from .openrouter import ChatCompletions, OpenRouter, ProviderError
from .trace import protect_file_credential
from ..student import LocalStudent


class HSE(ChatCompletions):
    provider = "hse"
    model = "Qwen/Qwen3-Coder-Next"
    name = "HSE"
    host = "hack-contest.hse-hack-club.ru"
    path = "/v1/chat/completions"
    key_path = Path("/etc/codehacker/hse-team.key")

    def load_key(self):
        try:
            # Nonblocking open lets us explicitly reject devices and FIFOs.
            fd = os.open(self.key_path, os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(fd, "rb", buffering=0) as stream:
                mode = os.fstat(stream.fileno()).st_mode
                if not stat.S_ISREG(mode) or mode & 0o077:
                    raise ProviderError(f"Expected an owner-only HSE key file at {self.key_path} (mode 0600)")
                raw = stream.read()
        except OSError:
            raise ProviderError(f"HSE credential unavailable at {self.key_path}") from None
        key = raw.strip()
        if not key or any(c < 33 or c > 126 for c in key):
            raise ProviderError(f"Expected one HSE bearer token in {self.key_path}")
        token = key.decode("ascii")
        protect_file_credential(token)
        return token


LLM_PROFILES = {
    "local-qwen3b": (LocalStudent.provider, LocalStudent.model),
    "openrouter-coder-next": (OpenRouter.provider, OpenRouter.model),
    "hse-coder-next": (HSE.provider, HSE.model),
}


def select_transport(settings):
    transports = {OpenRouter.provider: OpenRouter, HSE.provider: HSE, LocalStudent.provider: LocalStudent}
    provider = settings["provider"]
    if provider not in transports:
        raise ValueError("unknown harness provider")
    return transports[provider](settings)
