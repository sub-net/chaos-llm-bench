"""Zero-dependency async HTTP/1.1 + TLS SSE client for OpenAI-compatible servers."""

from __future__ import annotations

import asyncio
import json
import ssl
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StreamResult:
    ok: bool
    status_code: int = 0
    error: str = ""
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    decode_tok_s: float = 0.0
    tpot_ms: float = 0.0
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""


def _parse_url(base_url: str) -> tuple[str, str, int, str]:
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    return scheme, host, port, prefix


def _host_header(host: str, port: int, scheme: str) -> str:
    fmt_host = f"[{host}]" if ":" in host else host
    default_port = 443 if scheme == "https" else 80
    return fmt_host if port == default_port else f"{fmt_host}:{port}"


async def _open_conn(
    scheme: str, host: str, port: int, timeout_s: float, insecure_tls: bool = False
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    ssl_ctx = None
    if scheme == "https":
        ssl_ctx = ssl.create_default_context()
        if insecure_tls:
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE
    return await asyncio.wait_for(
        asyncio.open_connection(host, port, ssl=ssl_ctx, limit=4 * 1024 * 1024),
        timeout=timeout_s,
    )


async def _read_headers(reader: asyncio.StreamReader, timeout_s: float) -> tuple[int, dict[str, str]]:
    status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
    if not status_line:
        raise EOFError("empty HTTP response")
    parts = status_line.decode("latin-1").strip().split(" ", 2)
    status_code = int(parts[1]) if len(parts) >= 2 else 0
    headers: dict[str, str] = {}
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not line or line in (b"\r\n", b"\n"):
            break
        decoded = line.decode("latin-1").strip()
        if ":" in decoded:
            k, v = decoded.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_code, headers


async def _read_chunked_lines(reader: asyncio.StreamReader, timeout_s: float):
    buf = b""
    while True:
        size_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not size_line:
            break
        size_str = size_line.split(b";", 1)[0].strip()
        if not size_str:
            continue
        chunk_len = int(size_str, 16)
        if chunk_len == 0:
            await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            break
        chunk = await asyncio.wait_for(reader.readexactly(chunk_len), timeout=timeout_s)
        await asyncio.wait_for(reader.readexactly(2), timeout=timeout_s)  # trailing CRLF
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield line.rstrip(b"\r")
    if buf:
        yield buf.rstrip(b"\r")


async def _read_body_lines(
    reader: asyncio.StreamReader, headers: dict[str, str], timeout_s: float
):
    if "chunked" in headers.get("transfer-encoding", "").lower():
        async for line in _read_chunked_lines(reader, timeout_s):
            yield line
        return
    if "content-length" in headers:
        remaining = int(headers["content-length"])
        buf = b""
        while remaining > 0:
            data = await asyncio.wait_for(reader.read(min(65536, remaining)), timeout=timeout_s)
            if not data:
                break
            remaining -= len(data)
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                yield line.rstrip(b"\r")
        if buf:
            yield buf.rstrip(b"\r")
        return
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not line:
            break
        yield line.rstrip(b"\r\n")


async def http_get_json(
    base_url: str,
    path: str,
    api_key: str = "",
    timeout_s: float = 10.0,
    insecure_tls: bool = False,
) -> tuple[int, Any]:
    scheme, host, port, prefix = _parse_url(base_url)
    reader, writer = await _open_conn(scheme, host, port, timeout_s, insecure_tls)
    try:
        req_lines = [
            f"GET {prefix}{path} HTTP/1.1",
            f"Host: {_host_header(host, port, scheme)}",
            "Accept: application/json",
            "Connection: close",
        ]
        if api_key:
            req_lines.append(f"Authorization: Bearer {api_key}")
        writer.write(("\r\n".join(req_lines) + "\r\n\r\n").encode("ascii"))
        await writer.drain()
        status, headers = await _read_headers(reader, timeout_s)
        chunks = [line async for line in _read_body_lines(reader, headers, timeout_s)]
        raw = b"\n".join(chunks).decode("utf-8", errors="replace").strip()
        if not raw:
            return status, None
        try:
            return status, json.loads(raw)
        except json.JSONDecodeError:
            return status, raw
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    api_key: str = "",
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int | None = 42,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    extra_body: dict[str, Any] | None = None,
    timeout_s: float = 180.0,
    insecure_tls: bool = False,
) -> StreamResult:
    scheme, host, port, prefix = _parse_url(base_url)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        payload["seed"] = seed
    if tools:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if extra_body:
        payload.update(extra_body)

    body = json.dumps(payload).encode("utf-8")
    t_start = time.perf_counter()
    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    chunk_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    finish_reason = ""

    try:
        reader, writer = await _open_conn(scheme, host, port, timeout_s, insecure_tls)
    except Exception as exc:
        return StreamResult(ok=False, error=f"connect failed: {exc}")

    try:
        req_lines = [
            f"POST {prefix}/v1/chat/completions HTTP/1.1",
            f"Host: {_host_header(host, port, scheme)}",
            "Content-Type: application/json",
            "Accept: text/event-stream",
            f"Content-Length: {len(body)}",
            "Connection: close",
        ]
        if api_key:
            req_lines.append(f"Authorization: Bearer {api_key}")
        writer.write(("\r\n".join(req_lines) + "\r\n\r\n").encode("ascii") + body)
        await writer.drain()

        status, headers = await _read_headers(reader, timeout_s)
        if status != 200:
            err_lines = [line.decode("utf-8", "replace") async for line in _read_body_lines(reader, headers, timeout_s)]
            return StreamResult(
                ok=False,
                status_code=status,
                error=" ".join(err_lines)[:400],
                total_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        async for raw_line in _read_body_lines(reader, headers, timeout_s):
            if not raw_line.startswith(b"data:"):
                continue
            data_str = raw_line[5:].strip().decode("utf-8", errors="replace")
            if not data_str or data_str == "[DONE]":
                continue
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = evt.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                details = usage.get("completion_tokens_details") or {}
                if isinstance(details, dict) and details.get("reasoning_tokens"):
                    reasoning_tokens = int(details["reasoning_tokens"])

            choices = evt.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}

            piece = delta.get("content")
            rc = delta.get("reasoning_content") or delta.get("reasoning")
            tcs = delta.get("tool_calls")

            if (piece or rc or tcs) and t_first is None:
                t_first = time.perf_counter()

            if piece:
                content_parts.append(piece)
                chunk_tokens += 1
            if rc:
                reasoning_parts.append(rc)
                chunk_tokens += 1
            if isinstance(tcs, list):
                chunk_tokens += 1
                for tc in tcs:
                    idx = int(tc.get("index", 0))
                    entry = tool_acc.setdefault(
                        idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

        t_end = time.perf_counter()
        total_ms = (t_end - t_start) * 1000.0
        ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else total_ms
        eff_tokens = completion_tokens or chunk_tokens
        decode_s = max((t_end - (t_first or t_start)), 1e-6)
        decode_tokens = max(eff_tokens - 1, 1) if eff_tokens > 1 else eff_tokens
        decode_tok_s = decode_tokens / decode_s if eff_tokens > 0 else 0.0
        tpot_ms = (decode_s * 1000.0 / decode_tokens) if decode_tokens > 0 else 0.0

        return StreamResult(
            ok=True,
            status_code=200,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=eff_tokens,
            reasoning_tokens=reasoning_tokens,
            decode_tok_s=decode_tok_s,
            tpot_ms=tpot_ms,
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
            tool_calls=[tool_acc[i] for i in sorted(tool_acc)],
            finish_reason=finish_reason,
        )
    except Exception as exc:
        return StreamResult(
            ok=False,
            error=f"stream error: {exc}",
            total_ms=(time.perf_counter() - t_start) * 1000.0,
        )
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
