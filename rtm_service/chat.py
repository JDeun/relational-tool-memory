"""Operator-pinned local conversational inference with bounded inputs."""

from contextlib import asynccontextmanager
import json
import re

import httpx
from anyio import Semaphore, WouldBlock, fail_after

from .ledger import ServiceError
from .api import unique_fields
from .execution_summary import INSTRUCTION as EXECUTION_INSTRUCTION, INTENTS, INTENT_SCHEMA
from .memory import require, shape
from .verified_summary import INSTRUCTION, SCHEMA, checked_summary


CONTEXT_TOKENS = 4096
REPLY_TOKENS = 96
SUMMARY_TOKENS = 256
MAX_MESSAGES = 11
MAX_MESSAGE_BYTES = 3000
MAX_BACKEND_BYTES = 256 * 1024


def history(value):
    require(isinstance(value, list) and 1 <= len(value) <= MAX_MESSAGES and len(value) % 2 == 1,
            "Expected an alternating user and assistant history ending with a user message.")
    size = 0
    for i, message in enumerate(value):
        shape(message, ("role", "content"))
        role = "assistant" if i % 2 else "user"
        content = message["content"]
        require(message["role"] == role and isinstance(content, str) and bool(content.strip()),
                "Expected alternating user and assistant text.")
        try:
            size += len(content.encode("utf-8"))
        except UnicodeError as exc:
            raise ServiceError(422, "invalid_input", "Expected valid Unicode text.") from exc
    require(size <= MAX_MESSAGE_BYTES, f"Conversation text exceeds {MAX_MESSAGE_BYTES} UTF-8 bytes.")
    return value


def grounded_history(messages, forecast):
    probability = forecast["probability"]
    context = (
        "The service predicts the following for the selected tool request. "
        "This is an estimate from its evidence, and the tool has not been executed. "
        f"The probability of tool rejection is {probability:.6f}. "
        "Above 0.5 rejection is more likely, below 0.5 acceptance is more likely, and 0.5 is a tie. "
        "Use that result when answering about the selected tool. Do not invent an observed outcome."
    )
    return [{"role": "system", "content": context}, *messages]


class LocalChat:
    def __init__(self, model, digest, port=11434):
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}", model)
                or not re.fullmatch(r"[a-f0-9]{64}", digest) or not 1 <= port <= 65535):
            raise ValueError("Invalid chat model, SHA-256 digest or loopback port.")
        self.model = model
        self.digest = digest
        self._url = f"http://127.0.0.1:{port}"
        self._slot = Semaphore(1)

    async def _request(self, client, method, path, **kwargs):
        async with client.stream(method, path, **kwargs) as response:
            response.raise_for_status()
            payload = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=16 * 1024):
                if len(payload) + len(chunk) > MAX_BACKEND_BYTES:
                    raise ValueError("Response exceeds limit.")
                payload.extend(chunk)
            return json.loads(payload)

    async def _verify_model(self, client):
        tags = await self._request(client, "GET", "/api/tags")
        if not any(tag["name"] == self.model and tag["digest"] == self.digest for tag in tags["models"]):
            raise ServiceError(503, "chat_model_mismatch", "The configured conversation model is unavailable.")

    async def _is_loaded(self, client):
        running = await self._request(client, "GET", "/api/ps")
        return any(tag["name"] == self.model and tag["digest"] == self.digest
                   and tag.get("context_length") == CONTEXT_TOKENS for tag in running["models"])

    @asynccontextmanager
    async def _client(self, timeout):
        try:
            with fail_after(timeout):
                async with httpx.AsyncClient(base_url=self._url, trust_env=False, follow_redirects=False,
                                             timeout=httpx.Timeout(timeout, connect=3)) as client:
                    yield client
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError, RecursionError) as exc:
            raise ServiceError(503, "chat_unavailable", "Conversation inference did not return a valid response.") from exc

    @asynccontextmanager
    async def _inference(self, timeout):
        try:
            self._slot.acquire_nowait()
        except WouldBlock as exc:
            raise ServiceError(503, "chat_busy", "Conversation inference is busy.") from exc
        try:
            async with self._client(timeout) as client:
                await self._verify_model(client)
                yield client
        finally:
            self._slot.release()

    async def ready(self):
        try:
            async with self._client(3) as client:
                await self._verify_model(client)
                return await self._is_loaded(client)
        except ServiceError:
            return False

    async def warmup(self):
        async with self._inference(120) as client:
            reply = await self._request(client, "POST", "/api/chat", json={
                "model": self.model, "messages": [], "stream": False, "keep_alive": "2m",
                "options": {"num_ctx": CONTEXT_TOKENS},
            })
            if reply["model"] != self.model or reply["done"] is not True or not await self._is_loaded(client):
                raise ServiceError(503, "chat_not_ready", "The pinned conversation model is not resident.")

    async def _draft(self, client, messages, reply_tokens, *, schema=None):
        payload = {
            "model": self.model, "messages": messages, "stream": False, "think": False, "keep_alive": "2m",
            "options": {"seed": 47, "temperature": 0, "num_ctx": CONTEXT_TOKENS, "num_predict": reply_tokens},
        }
        if schema is not None:
            payload["format"] = schema
        if not await self._is_loaded(client):
            raise ServiceError(503, "chat_not_ready", "The pinned conversation model is not resident.")
        answer = await self._request(client, "POST", "/api/chat", json=payload)
        await self._verify_model(client)
        message, reason = answer["message"], answer["done_reason"]
        content, count = message["content"], answer["eval_count"]
        if (answer["model"] != self.model or answer["done"] is not True or message["role"] != "assistant"
                or message.get("tool_calls") or reason not in ("stop", "length")
                or not isinstance(content, str) or not content.strip()
                or type(count) is not int or not 1 <= count <= reply_tokens):
            raise ValueError("Invalid response.")
        content.encode("utf-8")
        return {"model": self.model, "model_digest": self.digest, "content": content, "finish_reason": reason}

    async def _complete(self, messages, reply_tokens, *, schema=None):
        async with self._inference(45) as client:
            return await self._draft(client, messages, reply_tokens, schema=schema)

    async def complete(self, messages):
        return await self._complete(messages, REPLY_TOKENS)

    async def execution_intent(self, messages):
        answer = await self._complete([{"role": "system", "content": EXECUTION_INSTRUCTION}, *messages],
                                      32, schema=INTENT_SCHEMA)
        if answer["finish_reason"] != "stop":
            return None
        try:
            value = json.loads(answer["content"], object_pairs_hook=unique_fields)
        except (ValueError, RecursionError):
            return None
        if isinstance(value, dict) and value.keys() == {"intent"} and value["intent"] in INTENTS:
            return value["intent"]
        return None

    async def verified_summary(self, messages):
        drafted = await self._complete([{"role": "system", "content": INSTRUCTION}, *messages],
                                       SUMMARY_TOKENS, schema=SCHEMA)
        answer = checked_summary(drafted["content"], messages)
        if answer is None:
            return {"status": "abstained", "content": None, "reason": "unverified_summary"}
        return {**drafted, "status": "completed", "content": answer}

    async def workflow_summary(self, workflow):
        withheld = {"status": "abstained", "fields": None, "reason": "unverified_workflow_summary"}
        async with self._inference(45) as client:
            messages, schema = workflow.selection()
            selected = await self._draft(client, messages, 128, schema=schema)
            plan = workflow.accepted_plan(selected["content"]) if selected["finish_reason"] == "stop" else {}
            if not plan:
                return withheld
            messages, schema = workflow.citation(plan)
            cited = await self._draft(client, messages, 224, schema=schema)
        fields = workflow.verified_fields(cited["content"], plan) if cited["finish_reason"] == "stop" else None
        if fields is None:
            return withheld
        return {"status": "completed", "fields": fields, "model": self.model, "model_digest": self.digest}

    async def confirms_workflow_argument(self, workflow, record, field, argument):
        return await self._confirm_workflow(*workflow.argument_confirmation(record, field, argument))

    async def confirms_workflow_payload(self, workflow, record, arguments):
        return await self._confirm_workflow(*workflow.payload_confirmation(record, arguments))

    async def _confirm_workflow(self, messages, schema):
        answer = await self._complete(messages, 24, schema=schema)
        if answer["finish_reason"] != "stop":
            return False
        try:
            decision = json.loads(answer["content"], object_pairs_hook=unique_fields)
        except (ValueError, RecursionError):
            return False
        return isinstance(decision, dict) and decision.keys() == {"confirmed"} and decision["confirmed"] is True
