import json
import secrets
import time

import requests

from src.config import NTFY_TOPIC

# NTF-AI speaks the ntfy protocol over plain HTTPS -- no SDK, no API key.
# The topic name IS the password: anyone who knows it can read and send.
# Keep it out of logs, repos, and transcripts; load it only from .env.
NTFY_BASE = "https://ntf-ai.app"


def _topic() -> str:
    if not NTFY_TOPIC:
        raise ValueError(
            "NTFY_TOPIC not set -- add it to .env (see .env.example)."
        )
    return NTFY_TOPIC


# ---------------------------------------------------------------------------
# Simple fire-and-forget notification
# ---------------------------------------------------------------------------

def send_notification(message: str, tags: list[str] | None = None) -> None:
    t = _topic()
    r = requests.post(
        f"{NTFY_BASE}/{t}",
        data=message.encode(),
        headers={"Tags": ",".join(tags or ["agent"])},
        timeout=20,
    )
    r.raise_for_status()


# ---------------------------------------------------------------------------
# Interactive question -- send, poll, settle
# ---------------------------------------------------------------------------

def ask_question(message: str, options: list[str], deadline_s: int = 120) -> str | None:
    """
    Send a notification with action buttons, wait for a reply, then settle the
    question so it leaves the Waiting list on all devices.

    Returns the chosen option string (button label or written reply text),
    or None if no reply arrives before deadline_s seconds.

    Both button taps (posted to the -answers topic) and written replies
    (sent directly to the main topic without the agent tag) are accepted.
    """
    t = _topic()
    request_id = secrets.token_hex(8)
    answers_url = f"{NTFY_BASE}/{t}-answers"

    actions = [
        {
            "action": "http",
            "label": opt,
            "url": answers_url,
            "method": "POST",
            "headers": {"Content-Type": "text/plain"},
            "body": f"reply:{request_id}:{opt}",
        }
        for opt in options
    ]

    resp = requests.post(
        NTFY_BASE,
        json={
            "topic": t,
            "sequence_id": request_id,
            "message": message,
            "tags": ["agent"],
            "actions": actions,
        },
        timeout=20,
    )
    resp.raise_for_status()
    # publish_time lets us filter for written replies that arrived *after* the question
    publish_time = resp.json().get("time", int(time.time()))

    answer = _poll_for_reply(t, request_id, answers_url, publish_time, deadline_s)
    _settle_question(t, request_id, message, answer)
    return answer


def _poll_for_reply(topic: str, request_id: str, answers_url: str,
                     publish_time: int, deadline_s: int) -> str | None:
    prefix = f"reply:{request_id}:"
    deadline = time.monotonic() + deadline_s
    poll_answers = f"{answers_url}/json?poll=1&since=all"
    poll_written = f"{NTFY_BASE}/{topic}/json?poll=1&since={publish_time - 1}"

    while time.monotonic() < deadline:
        # Button tap on the -answers topic
        try:
            r = requests.get(poll_answers, timeout=10)
            r.raise_for_status()
            for line in r.text.splitlines():
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                    body = msg.get("message", "")
                    if msg.get("event") == "message" and body.startswith(prefix):
                        return body[len(prefix):]
                except (json.JSONDecodeError, KeyError):
                    continue
        except Exception:
            pass

        # Written reply on the main topic (no agent tag = human wrote it)
        try:
            r = requests.get(poll_written, timeout=10)
            r.raise_for_status()
            for line in r.text.splitlines():
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                    if (msg.get("event") == "message"
                            and "agent" not in (msg.get("tags") or [])):
                        return msg["message"]
                except (json.JSONDecodeError, KeyError):
                    continue
        except Exception:
            pass

        time.sleep(5)

    return None


def _settle_question(topic: str, request_id: str, original_message: str,
                      answer: str | None) -> None:
    # Replace the question with the settled result on all devices -- same sequence_id,
    # no action buttons, priority 1 (low/quiet) so it doesn't re-alert.
    # This is what moves it off the Waiting list.
    settled = (
        f"{original_message}\n\n✓ Got: {answer}"
        if answer else
        f"{original_message}\n\n(no reply within deadline)"
    )
    try:
        requests.post(
            NTFY_BASE,
            json={
                "topic": topic,
                "sequence_id": request_id,
                "message": settled,
                "tags": ["agent"],
                "priority": 1,
            },
            timeout=10,
        )
    except Exception:
        pass  # settle failure is non-fatal -- trading already proceeded


def delete_notification(message_id: str) -> None:
    """Hard-delete a single message by its server-assigned ID (returned in POST responses)."""
    t = _topic()
    try:
        requests.delete(f"{NTFY_BASE}/{t}/{message_id}", timeout=10)
    except Exception:
        pass
