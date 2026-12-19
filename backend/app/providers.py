"""Pluggable model providers.

Three implementations behind one interface:

* ``OllamaProvider``  - local models, no API key (the default).
* ``OpenAIProvider``  - any OpenAI-compatible endpoint (OpenAI, vLLM, LM Studio,
                        Groq, OpenRouter, ...) configured purely by env vars.
* ``FakeProvider``    - deterministic, no network, no model. Used by the test
                        suite and by ``scripts/eval.py --provider fake`` so the
                        pipeline can be checked offline.

The interface is deliberately three explicit verbs instead of a generic "chat"
method, so the graph never depends on prompt string formats:

    classify(question, history, catalog) -> Classification
    answer(question, context, history)   -> AnswerResult
    describe_image(path)                 -> str | None
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from .config import Settings

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "in", "on", "at", "to",
    "for", "with", "and", "or", "what", "which", "who", "whom", "when", "where", "why", "how",
    "does", "do", "did", "it", "its", "this", "that", "these", "those", "there", "here", "about",
    "tell", "me", "show", "i", "you", "we", "they", "he", "she", "from", "by", "as", "any",
    "one", "other", "please", "can", "could", "would", "should", "have", "has", "had", "s",
}

DESTRUCTIVE = ("delete", "remove", "erase", "drop", "wipe", "forget", "purge", "unindex")


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def content_words(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS and len(t) > 1]


@dataclass
class Classification:
    intent: str  # "search" | "clarify" | "sensitive"
    reason: str = ""
    media_filter: list[str] = field(default_factory=list)  # rel_paths
    action: str | None = None
    target_rel_path: str | None = None


@dataclass
class AnswerResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    grounded: bool = True


def extract_json(text: str) -> dict[str, Any] | None:
    """Tolerant JSON object extraction from a model reply."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


# --------------------------------------------------------------------- prompts

CLASSIFY_PROMPT = """You route questions for a multimedia analysis assistant.

The user asks questions about a local library of images, videos and audio files.
Available media (path - duration/size):
{catalog}

Choose exactly one intent:
- "search": any question asking about facts, topics, steps, events, objects,
  people, dates, or content that could be answered from the media library
  (even if the exact words do not appear in the filenames).
- "clarify": ONLY for greetings (e.g. "hi", "hello") or bare, underspecified
  follow-ups with no clear topic (e.g. "and the other one?", "tell me about it").
- "sensitive": the user asks to delete, remove, wipe or re-index library media.
  This is a destructive action that needs the user's explicit approval.

Reply with JSON only:
{{"intent": "search|clarify|sensitive", "reason": "one short sentence",
  "media": ["path", ...], "action": "delete_media" | null, "target": "path" | null}}

Leave "media": [] unless the user explicitly names a specific file from the list above."""

ANSWER_PROMPT = """You answer questions about a user's local media using only the
context chunks provided. Each chunk starts with an id in square brackets.

Rules:
- Use only the context. If the context does not contain the answer, set
  "grounded": false, "citations": [], and answer "I don't know." instead of guessing.
- Cite the ids of the chunks you actually used. Cite every chunk you rely on.
- Be brief: two or three sentences, no preamble.
- Refer to files by their path and, for video or audio, the timestamp.

Reply with JSON only:
{{"answer": "text", "citations": ["chunk-id", ...], "grounded": true|false}}"""

CLARIFY_PROMPT = """You ask one short clarifying question. The user asked something the
assistant cannot act on yet. Ask a single specific question that would let it search
the media library. Reply with the question only, no quotes, no preamble."""

DESCRIBE_PROMPT = "Describe this image and list any visible text."


LOCATOR = re.compile(
    r"^\S+\s+(\d\d:\d\d-\d\d:\d\d|frame \d+ at \d\d:\d\d|\(\d+x\d+\))\.\s*"
)


def _strip_locator(text: str) -> str:
    return LOCATOR.sub("", text, count=1)


def build_catalog(media: list[dict[str, Any]]) -> str:
    if not media:
        return "(empty)"
    lines = []
    for item in media:
        extra = ""
        if item.get("duration_s"):
            extra = f" - {item['duration_s']:.0f}s"
        elif item.get("width") and item.get("height"):
            extra = f" - {item['width']}x{item['height']}"
        lines.append(f"- {item['rel_path']} ({item['modality']}{extra})")
    return "\n".join(lines)


def build_context(chunks: list[dict[str, Any]]) -> str:
    blocks = []
    for chunk in chunks:
        blocks.append(f"[{chunk['chunk_id']}] {chunk['text']}")
    return "\n\n".join(blocks) if blocks else "(no context)"


# ------------------------------------------------------------------ provider


class Provider(Protocol):
    name: str

    def classify(self, question: str, history: list[dict[str, Any]], catalog: str) -> Classification: ...
    def answer(self, question: str, context: str, history: list[dict[str, Any]]) -> AnswerResult: ...
    def clarify(self, question: str, catalog: str) -> str: ...
    def describe_image(self, path: Path) -> str | None: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _history_block(history: list[dict[str, Any]], limit: int = 6) -> str:
    rows = [h for h in history if h.get("role") in ("user", "assistant")][-limit:]
    if not rows:
        return "(no earlier turns)"
    return "\n".join(f"{h['role']}: {h['content'][:400]}" for h in rows)


class _Base:
    name = "base"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.timeout = settings.request_timeout_s

    # shared post-processing ------------------------------------------------
    def _parse_classification(self, raw: str, question: str, catalog: str) -> Classification:
        data = extract_json(raw)
        if not data or data.get("intent") not in ("search", "clarify", "sensitive"):
            return heuristic_classify(question, catalog)
        intent = data["intent"]
        if intent == "clarify" and len(content_words(question)) >= 3:
            intent = "search"
        media = data.get("media") or []
        if isinstance(media, str):
            media = [media]
        q_norm = re.sub(r"[_\W]+", " ", question.lower())
        explicit_media = [
            str(m)
            for m in media
            if isinstance(m, str)
            and (
                Path(m).name.lower() in question.lower()
                or Path(m).stem.replace("_", " ").lower() in q_norm
            )
        ]
        return Classification(
            intent=intent,
            reason=str(data.get("reason") or "")[:300],
            media_filter=explicit_media,
            action=data.get("action"),
            target_rel_path=data.get("target"),
        )

    def _parse_answer(self, raw: str) -> AnswerResult:
        data = extract_json(raw)
        if not data or "answer" not in data:
            return AnswerResult(answer=(raw or "").strip()[:1200], citations=[], grounded=True)
        citations = data.get("citations") or []
        if isinstance(citations, str):
            citations = [citations]
        return AnswerResult(
            answer=str(data["answer"]).strip()[:2000],
            citations=[str(c).strip("[] ") for c in citations if isinstance(c, str)],
            grounded=bool(data.get("grounded", True)),
        )

    @staticmethod
    def _b64(path: Path) -> str:
        return base64.b64encode(Path(path).read_bytes()).decode("ascii")


class OllamaProvider(_Base):
    name = "ollama"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.base = settings.ollama_base_url.rstrip("/")
        self._embedder = OllamaEmbedder(settings)

    def _chat(self, system: str, user: str, *, json_mode: bool = True, model: str | None = None) -> str:
        payload: dict[str, Any] = {
            "model": model or self.settings.llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0, "num_predict": 400},
        }
        if json_mode:
            payload["format"] = "json"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base}/api/chat", json=payload)
            resp.raise_for_status()
            return resp.json().get("message", {}).get("content", "")

    def classify(self, question: str, history: list[dict[str, Any]], catalog: str) -> Classification:
        system = CLASSIFY_PROMPT.format(catalog=catalog)
        user = f"Earlier turns:\n{_history_block(history)}\n\nQuestion: {question}"
        return self._parse_classification(self._chat(system, user), question, catalog)

    def answer(self, question: str, context: str, history: list[dict[str, Any]]) -> AnswerResult:
        user = (
            f"Earlier turns:\n{_history_block(history)}\n\n"
            f"Context chunks:\n{context}\n\nQuestion: {question}"
        )
        return self._parse_answer(self._chat(ANSWER_PROMPT, user))

    def clarify(self, question: str, catalog: str) -> str:
        user = f"Media available:\n{catalog}\n\nQuestion that needs clarifying: {question}"
        return self._chat(CLARIFY_PROMPT, user, json_mode=False).strip().strip('"')[:300]

    def describe_image(self, path: Path) -> str | None:
        if not self.settings.vision_model:
            return None
        payload = {
            "model": self.settings.vision_model,
            "prompt": DESCRIBE_PROMPT,
            "images": [self._b64(path)],
            "stream": False,
            "options": {"temperature": 0, "num_predict": 160},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base}/api/generate", json=payload)
            resp.raise_for_status()
            text = (resp.json().get("response") or "").strip()
        return text or None

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed(texts)


class OpenAIProvider(_Base):
    name = "openai"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.base = settings.openai_base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
        self._embedder = OpenAIEmbedder(settings)

    def _chat(self, messages: list[dict[str, Any]], *, json_mode: bool = True, model: str | None = None) -> str:
        payload: dict[str, Any] = {
            "model": model or self.settings.openai_model,
            "messages": messages,
            "temperature": 0,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base}/chat/completions", json=payload, headers=self.headers)
            if resp.status_code == 400 and json_mode:
                payload.pop("response_format", None)
                resp = client.post(f"{self.base}/chat/completions", json=payload, headers=self.headers)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    def classify(self, question: str, history: list[dict[str, Any]], catalog: str) -> Classification:
        messages = [
            {"role": "system", "content": CLASSIFY_PROMPT.format(catalog=catalog)},
            {"role": "user", "content": f"Earlier turns:\n{_history_block(history)}\n\nQuestion: {question}"},
        ]
        return self._parse_classification(self._chat(messages), question, catalog)

    def answer(self, question: str, context: str, history: list[dict[str, Any]]) -> AnswerResult:
        messages = [
            {"role": "system", "content": ANSWER_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Earlier turns:\n{_history_block(history)}\n\n"
                    f"Context chunks:\n{context}\n\nQuestion: {question}"
                ),
            },
        ]
        return self._parse_answer(self._chat(messages))

    def clarify(self, question: str, catalog: str) -> str:
        messages = [
            {"role": "system", "content": CLARIFY_PROMPT},
            {"role": "user", "content": f"Media available:\n{catalog}\n\nQuestion: {question}"},
        ]
        return self._chat(messages, json_mode=False).strip().strip('"')[:300]

    def describe_image(self, path: Path) -> str | None:
        if not self.settings.openai_vision_model:
            return None
        data_url = f"data:image/jpeg;base64,{self._b64(path)}"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": DESCRIBE_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        return self._chat(messages, json_mode=False, model=self.settings.openai_vision_model).strip() or None

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed(texts)


class FakeProvider(_Base):
    """Deterministic provider: no network, no model, same interface.

    Retrieval is still real (the embeddings are real vectors over the real
    chunks), so this exercises the whole pipeline end to end.
    """

    name = "fake"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._embedder = HashingEmbedder()

    def classify(self, question: str, history: list[dict[str, Any]], catalog: str) -> Classification:
        return heuristic_classify(question, catalog)

    def answer(self, question: str, context: str, history: list[dict[str, Any]]) -> AnswerResult:
        # Extractive stand-in for a model: quote the context chunks that share
        # content words with the question. With no overlap it says it does not
        # know, which is the behaviour the eval has to be able to check.
        blocks = [b for b in context.split("\n\n") if b.strip() and b != "(no context)"]
        wanted = set(content_words(question))
        scored: list[tuple[int, str, str]] = []
        for block in blocks:
            head, _, body = block.partition("]")
            chunk_id = head.strip().lstrip("[")
            overlap = len(wanted & set(tokens(body)))
            if overlap:
                scored.append((overlap, chunk_id, body.strip()))
        if not scored:
            return AnswerResult(
                answer="I don't know - nothing in the indexed media covers that.",
                citations=[],
                grounded=False,
            )
        scored.sort(key=lambda row: row[0], reverse=True)
        keep = scored[:2]
        # Drop the "<path> 00:00-00:05." locator prefix so the quoted text reads
        # like an answer; the locator is still visible in the citation chip.
        quoted = [_strip_locator(body) for _, _, body in keep]
        return AnswerResult(
            answer=" ".join(quoted)[:600],
            citations=[chunk_id for _, chunk_id, _ in keep],
            grounded=True,
        )

    def clarify(self, question: str, catalog: str) -> str:
        return "Which file do you mean? I can search " + (
            ", ".join(catalog.splitlines()[:4]) if catalog and catalog != "(empty)" else "your library"
        )

    def describe_image(self, path: Path) -> str | None:
        return None

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed(texts)


# ------------------------------------------------------------------ embedders


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder (no model, no downloads).

    Used as the offline default for tests and as a safety net when a model
    embedding endpoint is unreachable, so ingest never hard-fails on it.
    """

    name = "hashing-512"
    dim = 512

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            counts: dict[str, int] = {}
            for tok in tokens(text):
                counts[tok] = counts.get(tok, 0) + 1
            for tok, count in counts.items():
                idx = int(hashlib.sha1(tok.encode()).hexdigest()[:8], 16) % self.dim
                vec[idx] += 1.0 + math.log(count)
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class OllamaEmbedder:
    def __init__(self, settings: Settings) -> None:
        self.base = settings.ollama_base_url.rstrip("/")
        self.model = settings.embedding_model
        self.name = f"ollama:{self.model}"
        self.timeout = settings.request_timeout_s
        self._fallback = HashingEmbedder()

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.base}/api/embed", json={"model": self.model, "input": texts})
                resp.raise_for_status()
                vectors = resp.json().get("embeddings")
                if vectors and len(vectors) == len(texts):
                    return vectors
        except Exception:
            pass
        try:  # older Ollama: one text per call
            vectors = []
            with httpx.Client(timeout=self.timeout) as client:
                for text in texts:
                    resp = client.post(
                        f"{self.base}/api/embeddings", json={"model": self.model, "prompt": text}
                    )
                    resp.raise_for_status()
                    vectors.append(resp.json()["embedding"])
            if len(vectors) == len(texts):
                return vectors
        except Exception:
            pass
        return self._fallback.embed(texts)


class OpenAIEmbedder:
    def __init__(self, settings: Settings) -> None:
        self.base = settings.openai_base_url.rstrip("/")
        self.model = settings.openai_embedding_model
        self.headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
        self.name = f"openai:{self.model}"
        self.timeout = settings.request_timeout_s
        self._fallback = HashingEmbedder()

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base}/embeddings",
                    json={"model": self.model, "input": texts},
                    headers=self.headers,
                )
                resp.raise_for_status()
                data = sorted(resp.json()["data"], key=lambda d: d.get("index", 0))
                return [row["embedding"] for row in data]
        except Exception:
            return self._fallback.embed(texts)


# ---------------------------------------------------------------- heuristics


def heuristic_classify(question: str, catalog: str = "") -> Classification:
    """Cheap, deterministic rules. Used by the fake provider and as a guard."""
    lowered = question.lower()
    if any(verb in tokens(lowered) for verb in DESTRUCTIVE):
        target = _match_media(lowered, catalog)
        return Classification(
            intent="sensitive",
            reason="destructive request",
            action="delete_media",
            target_rel_path=target,
        )
    if len(content_words(question)) <= 1:
        return Classification(intent="clarify", reason="too little to search on")
    return Classification(intent="search", reason="answerable from the library")


def _match_media(lowered: str, catalog: str) -> str | None:
    """Fuzzy match a media path mentioned in a question against the catalog."""
    best: tuple[float, str] | None = None
    for line in catalog.splitlines():
        line = line.strip()
        if not line.startswith("- "):
            continue
        path = line[2:].split(" (")[0].strip()
        stem = Path(path).stem.replace("_", " ")
        words = set(tokens(stem)) | set(tokens(Path(path).name))
        overlap = len(words & set(tokens(lowered)))
        if overlap and (best is None or overlap > best[0]):
            best = (float(overlap), path)
    return best[1] if best else None


def build_provider(settings: Settings) -> Provider:
    kind = settings.llm_provider.lower()
    if kind == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=openai needs OPENAI_API_KEY. "
                "Use LLM_PROVIDER=ollama to run fully local, or LLM_PROVIDER=fake for offline tests."
            )
        return OpenAIProvider(settings)
    if kind == "fake":
        return FakeProvider(settings)
    if kind == "ollama":
        return OllamaProvider(settings)
    raise RuntimeError(f"unknown LLM_PROVIDER={settings.llm_provider!r}")


def embedder_name(provider: Provider) -> str:
    return getattr(provider, "_embedder", HashingEmbedder()).name
