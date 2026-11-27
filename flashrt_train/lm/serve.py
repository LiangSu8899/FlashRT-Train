"""A serving loop over a ``lm.Decoder``: requests that carry a whole prompt, served from sessions that already hold part
of it.

A host's rollout sends, turn after turn, the conversation so far (token ids with the images' placeholder tokens, and
the images) and asks for the next answer. Here a session is a context that only grows, so a request is matched to the
session whose tokens are a prefix of its prompt; what the session lacks is given to it in pieces, next to the decode
steps of the other requests, and then the request decodes with them. Nothing is recomputed that a session holds, and
nothing a session holds depends on what it was batched with.

The loop is synchronous and single-threaded: ``submit`` queues a request, ``tick`` makes one call of the decoder and
returns the requests it finished. Positions follow the model family's rule (text: one index on the three axes; an
image of h x w merged patches: its start on the time axis, start + row and start + column on the others, and the
index then advances by max(h, w)).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from flashrt_train import lm


@dataclass
class Image:
    """An image as the decoder takes it: the embeddings of its h x w merged patches, row by row."""

    embeds: np.ndarray  # [h * w, hidden], the decoder's embed dtype
    grid: tuple[int, int]  # (h, w)


@dataclass(eq=False)  # a request is itself: the queues find it by identity
class Request:
    ids: np.ndarray  # the prompt
    max_tokens: int
    stops: tuple[int, ...]
    temperature: float = 1.0
    # the answer
    tokens: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    # with the decoder's heads on: per token the k most probable tokens of its distribution, a piece per step
    head_ids: list[np.ndarray] = field(default_factory=list)
    head_log_probs: list[np.ndarray] = field(default_factory=list)
    stop_reason: Optional[str] = None  # "stop" | "length" | "aborted"
    held: int = 0  # rows of the prompt the session already held
    steps: int = 0  # decode steps the answer took
    drafted: int = 0  # drafts brought to those steps
    done: bool = False
    # internal
    session: Optional["_Session"] = None
    stream: Optional[lm.Stream] = None
    rows: Optional[lm.Rows] = None  # the prompt's rows the session lacks, all of them
    given: int = 0  # how many of those rows the session has been given
    image: Optional[Callable[[int], Image]] = None
    tag: object = None  # the host's own handle


def prompt_rows(
    session: int,
    new: np.ndarray,
    position: int,
    images: int,
    image_token: int,
    hidden: int,
    image: Optional[Callable[[int], Image]],
) -> tuple[Optional[lm.Rows], int, int]:
    """The rows of the tokens ``new`` after a context whose next rotary index is ``position`` and that holds ``images``
    images: their positions by the family's rule and the embeddings of their image tokens (``image(i)`` is the
    prompt's i-th image). Returns the rows (None when there are none), the next rotary index and the image count."""
    m = new.size
    if m == 0:
        return None, position, images
    pos = np.empty((3, m), dtype=np.int64)
    embed_at = np.full(m, -1, dtype=np.int32)
    embeds = []
    cur, index, offset, i = position, images, 0, 0
    is_image = new == image_token
    edges = np.flatnonzero(np.diff(is_image.astype(np.int8))) + 1  # where a run of text or of image tokens ends
    for j in np.append(edges, m):
        n = int(j) - i
        if not is_image[i]:
            pos[:, i:j] = cur + np.arange(n)
            cur += n
        else:
            if image is None:
                raise ValueError("the prompt has image tokens and the request no images")
            picture = image(index)
            h, w = picture.grid
            if h * w != n or picture.embeds.shape != (n, hidden):
                raise ValueError(f"image {index}: {n} placeholder tokens for {h} x {w} patches of {picture.embeds.shape}")
            pos[0, i:j] = cur
            pos[1, i:j] = cur + np.repeat(np.arange(h), w)
            pos[2, i:j] = cur + np.tile(np.arange(w), h)
            embed_at[i:j] = offset + np.arange(n)
            embeds.append(picture.embeds)
            offset += n
            cur += max(h, w)
            index += 1
        i = int(j)
    return lm.Rows(session, new, pos, np.concatenate(embeds) if embeds else None, embed_at if embeds else None), cur, index


class _Session:
    def __init__(self, slot: int, max_len: int) -> None:
        self.slot = slot
        self.tokens = np.empty(max_len, dtype=np.int64)  # what the session holds
        self.length = 0
        self.position = 0  # the rotary index of the next token
        self.images = 0  # images it holds
        self.seed = 0
        self.busy = False
        self.used = 0  # the tick it last served


class Server:
    def __init__(
        self,
        decoder: lm.Decoder,
        image_token: int,
        drafts: int = 3,
        sampled: bool = True,
        prefill_rows: int = 256,
        idle_prefill_rows: int = 1024,
        seed: int = 0,
    ) -> None:
        self.decoder = decoder
        self.image_token = image_token
        self.drafts = min(drafts, lm.MAX_DRAFTS) if decoder.has_draft_head else 0
        self.sampled = sampled
        self.prefill_rows, self.idle_prefill_rows = prefill_rows, idle_prefill_rows
        self.seed = seed
        self.sessions = [_Session(i, decoder.max_len) for i in range(decoder.max_sessions)]
        self.waiting: list[Request] = []  # no session yet
        self.filling: list[Request] = []  # being given their prompt's rows
        self.decoding: list[Request] = []
        self.ticks = 0
        self.serial = 0
        self.stats = {"requests": 0, "prompt_rows": 0, "held_rows": 0, "new_sessions": 0, "evictions": 0, "tokens": 0, "steps": 0,
                      "stream_steps": 0, "context_rows": 0, "freed_for_room": 0}

    # ---- requests ----------------------------------------------------------------------------------------------
    def submit(
        self,
        ids: Sequence[int],
        max_tokens: int,
        stops: Sequence[int] = (),
        temperature: float = 1.0,
        image: Optional[Callable[[int], Image]] = None,
        seed: Optional[int] = None,
        tag: object = None,
    ) -> Request:
        """Queues a request: ``ids`` is the whole prompt; ``image(i)`` gives the prompt's i-th image when the session
        does not hold it yet. ``seed``: of a new session's draws (a session keeps its seed)."""
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        if ids.size < 1 or max_tokens < 1:
            raise ValueError("a request has a prompt and room to answer")
        if ids.size - 1 + max_tokens > self.decoder.max_len:
            raise ValueError(f"prompt of {ids.size} tokens and {max_tokens} to generate exceed the sessions' {self.decoder.max_len} rows")
        if ids[-1] == self.image_token:
            raise ValueError("a prompt ends with a text token")
        request = Request(ids=ids, max_tokens=max_tokens, stops=tuple(int(s) for s in stops), temperature=temperature, image=image, tag=tag)
        request._seed = seed
        self.stats["requests"] += 1
        self.stats["prompt_rows"] += int(ids.size)
        if not self._place(request):
            self.waiting.append(request)
        return request

    def idle(self) -> bool:
        return not (self.waiting or self.filling or self.decoding)

    def forget(self) -> None:
        """Every session given up, in the decoder and here: what the sessions hold is no longer what a request would be
        given (the decoder's weights changed, or its sessions served something else, an update's forward)."""
        if not self.idle():
            raise RuntimeError("forget() with requests in flight")
        for s in self.sessions:
            self.decoder.reset(s.slot)
            s.length, s.position, s.images, s.busy = 0, 0, 0, False

    def abort(self, request: Request) -> None:
        """Ends a request where it is. Its session keeps what it was given: a later prompt that extends it goes on."""
        if request.done:
            return
        for queue in (self.waiting, self.filling, self.decoding):
            if request in queue:
                queue.remove(request)
        self._finish(request, "aborted")

    def _place(self, request: Request) -> bool:
        ids = request.ids
        best = None
        for s in self.sessions:
            if s.busy or s.length == 0 or s.length > ids.size - 1:
                continue
            if best is not None and s.length <= best.length:
                continue
            n = s.length
            if s.tokens[0] == ids[0] and s.tokens[n - 1] == ids[n - 1] and np.array_equal(s.tokens[:n], ids[:n]):
                best = s
        if best is None:
            free = [s for s in self.sessions if not s.busy]
            if not free:
                return False
            empty = [s for s in free if s.length == 0]
            best = empty[0] if empty else min(free, key=lambda s: s.used)
            if best.length:
                self.stats["evictions"] += 1
            self.decoder.reset(best.slot)
            best.length, best.position, best.images = 0, 0, 0
            self.serial += 1
            seed = request._seed if request._seed is not None else self.seed * 0x9E3779B97F4A7C15 + self.serial
            best.seed = seed & 0xFFFFFFFFFFFFFFFF
            self.stats["new_sessions"] += 1
        best.busy = True
        request.session = best
        request.held = best.length
        self.stats["held_rows"] += best.length
        self._rows(request)
        (self.filling if request.rows is not None else self.decoding).append(request)
        if request.rows is None:
            self._start(request)
        return True

    def _rows(self, request: Request) -> None:
        """The rows the session lacks: the prompt after what it holds, but for the last token."""
        s, ids = request.session, request.ids
        new = ids[s.length : ids.size - 1]
        request.given = 0
        request.rows, request._position, request._images = prompt_rows(
            s.slot, new, s.position, s.images, self.image_token, self.decoder.hidden, request.image
        )

    def _start(self, request: Request) -> None:
        """The prompt is held but for its last token: the request's stream starts from that token."""
        s, ids = request.session, request.ids
        n = ids.size - 1
        s.tokens[s.length : n] = ids[s.length : n]
        s.length, s.position, s.images = n, request._position, request._images
        request.rows = None
        request.stream = lm.Stream(session=s.slot, seed=s.seed, next=int(ids[-1]), position=s.position, limit=request.max_tokens)

    def _finish(self, request: Request, reason: str) -> None:
        request.stop_reason, request.done = reason, True
        if request.session is not None:
            request.session.busy = False
            request.session.used = self.ticks
        for waiting in list(self.waiting):  # a session is free: the requests that waited for one
            if self._place(waiting):
                self.waiting.remove(waiting)

    # ---- the loop ----------------------------------------------------------------------------------------------
    def tick(self) -> list[Request]:
        """One call of the decoder: a piece of the waiting prompts' rows and a step of every decoding request."""
        if not (self.filling or self.decoding):
            return []
        self.ticks += 1
        budget = self.prefill_rows if self.decoding else self.idle_prefill_rows
        # room in the caches for this call's rows (a session takes them in blocks): the sessions no request holds are
        # given up, the least recently used first, until there is
        need = budget + (len(self.decoding) + len(self.filling)) * 768
        while self.decoder.free_rows() < need:
            idle = [s for s in self.sessions if not s.busy and s.length]
            if not idle:
                break  # every session is serving a request: the call fails if it runs out
            oldest = min(idle, key=lambda s: s.used)
            self.decoder.reset(oldest.slot)
            oldest.length, oldest.position, oldest.images = 0, 0, 0
            self.stats["freed_for_room"] += 1
        context, pieces = [], []
        for request in self.filling:
            if budget <= 0:
                break
            rows = request.rows
            a = request.given
            b = min(rows.ids.size, a + budget)
            piece = lm.Rows(rows.session, rows.ids[a:b], rows.pos[:, a:b])
            if rows.embeds is not None:
                at = rows.embed_at[a:b]
                inside = at >= 0
                if inside.any():
                    low, high = int(at[inside].min()), int(at[inside].max())
                    piece.embeds = rows.embeds[low : high + 1]
                    piece.embed_at = np.where(inside, at - low, -1).astype(np.int32)
            context.append(piece)
            pieces.append((request, b))
            budget -= b - a
        streams = [r.stream for r in self.decoding]
        stepping = list(self.decoding)
        stops = sorted({t for r in stepping for t in r.stops})
        temperature = stepping[0].temperature if stepping else 1.0
        if any(r.temperature != temperature for r in stepping):
            raise NotImplementedError("the streams of a step share one temperature")
        if any(set(r.stops) != set(stops) for r in stepping):
            raise NotImplementedError("the streams of a step share their stop tokens")
        for r in stepping:
            r.stream.limit = r.max_tokens - len(r.tokens)
            r.drafted += len(r.stream.drafts)
        self.decoder.step(context, streams, temperature, stops)
        self.stats["steps"] += 1
        self.stats["stream_steps"] += len(streams)
        self.stats["context_rows"] += sum(c.ids.size for c in context)
        finished = []
        for request, b in pieces:
            request.given = b
            if b == request.rows.ids.size:
                self.filling.remove(request)
                self._start(request)
                self.decoding.append(request)
        for request in stepping:
            s, stream = request.session, request.stream
            emitted = stream.tokens
            # the session now holds the token the step started from and the drafts that were kept: all it emitted but
            # the last, which is the stream's next
            kept = [int(request.ids[-1]) if not request.tokens else request.tokens[-1]] + emitted[:-1]
            s.tokens[s.length : s.length + len(kept)] = kept
            s.length += len(kept)
            s.position = stream.position
            request.tokens += emitted
            request.log_probs += stream.log_probs
            if stream.head_ids is not None:
                request.head_ids.append(stream.head_ids)
                request.head_log_probs.append(stream.head_log_probs)
            request.steps += 1
            self.stats["tokens"] += len(emitted)
            if emitted[-1] in request.stops:
                reason = "stop"
            elif len(request.tokens) >= request.max_tokens:
                reason = "length"
            else:
                continue
            finished.append((request, reason))
        if self.drafts and stepping:
            self.decoder.propose(streams, self.drafts, self.sampled, temperature)
        for request, reason in finished:
            self.decoding.remove(request)
            self._finish(request, reason)
        return [request for request, _ in finished]
