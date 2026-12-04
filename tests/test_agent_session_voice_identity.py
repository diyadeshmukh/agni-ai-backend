
import asyncio
from unittest.mock import MagicMock

import pytest

from app.services import agent_session_manager as session_manager_module


DEFAULT_WELCOME = (
    "Hello! Welcome to our customer support. "
    "How can I help you today?"
)


class FakeWarmSlot:
    def __init__(self, process, captured):
        self.process = process
        self.captured = captured

    def handoff(self, session_env):
        self.captured.update(session_env)

    def stop(self):
        pass


@pytest.mark.parametrize("worker_mode", ["warm", "cold"])
@pytest.mark.parametrize(
    "voice_name, provider_voice_id",
    [
        ("Rachel", "elevenlabs-rachel"),
        ("Aria", "elevenlabs-aria"),
    ],
)
@pytest.mark.parametrize(
    "welcome_message, expected_welcome",
    [
        (
            DEFAULT_WELCOME,
            "Hello! I am {name}. Welcome to our customer support. "
            "How can I help you today?",
        ),
        (
            "Hello {{agent_name}}, welcome to Agni AI.",
            "Hello {name}, welcome to Agni AI.",
        ),
    ],
)
def test_selected_voice_identity_reaches_worker(
    monkeypatch,
    worker_mode,
    voice_name,
    provider_voice_id,
    welcome_message,
    expected_welcome,
):
    manager = session_manager_module.AgentSessionManager()

    monkeypatch.setenv("LIVEKIT_URL", "ws://localhost:7880")

    monkeypatch.setattr(
        manager,
        "create_frontend_token",
        lambda **kwargs: "test-token",
    )

    voice = MagicMock()
    voice.id = f"voice-{voice_name.lower()}"
    voice.name = voice_name
    voice.gender = "female"
    voice.provider = "elevenlabs"
    voice.provider_voice_id = provider_voice_id
    voice.languages = frozenset({"english"})

    monkeypatch.setattr(
        session_manager_module,
        "get_voice_profile",
        lambda voice_id: voice,
    )

    process = MagicMock()
    process.pid = 12345
    process.poll.return_value = None

    captured_env = {}

    if worker_mode == "warm":
        warm_slot = FakeWarmSlot(process, captured_env)

        async def acquire_warm_slot():
            return warm_slot

        monkeypatch.setattr(
            manager,
            "_acquire_warm_slot",
            acquire_warm_slot,
        )

    else:
        async def acquire_no_warm_slot():
            return None

        monkeypatch.setattr(
            manager,
            "_acquire_warm_slot",
            acquire_no_warm_slot,
        )

        def fake_popen(*args, **kwargs):
            captured_env.update(kwargs["env"])
            return process

        monkeypatch.setattr(
            session_manager_module.subprocess,
            "Popen",
            fake_popen,
        )

    system_prompt = (
        "You are {{agent_name}}, the Agni AI support assistant."
    )

    session, token = asyncio.run(
        manager.create_session(
            language="english",
            system_prompt=system_prompt,
            welcome_message=welcome_message,
            voice_id=voice.id,
        )
    )

    expected_welcome = expected_welcome.format(name=voice_name)

    assert token == "test-token"
    assert session.started_warm is (worker_mode == "warm")

    assert captured_env["AGNI_SESSION_SYSTEM_PROMPT"] == (
        f"You are {voice_name}, the Agni AI support assistant."
    )

    assert captured_env["AGNI_SESSION_WELCOME_MESSAGE"] == (
        expected_welcome
    )

    assert captured_env["AGNI_SESSION_VOICE_ID"] == provider_voice_id
    assert captured_env["AGNI_SESSION_VOICE_GENDER"] == "female"
