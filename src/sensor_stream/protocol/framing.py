"""Incremental parser for SensorStream's 13-byte Wi-Fi chunk headers."""

from dataclasses import dataclass, field
from struct import Struct

from ..config import ReceiverConfig
from ..errors import ProtocolError

# Network byte order: message ID, chunk index, final-chunk flag, payload size.
HEADER = Struct("!IIBI")


@dataclass
class _Assembly:
    started: float
    chunks: dict[int, bytes] = field(default_factory=dict)
    size: int = 0
    last: int | None = None


class ChunkParser:
    def __init__(self, config: ReceiverConfig) -> None:
        self.config = config
        self.buffer = bytearray()
        self.pending: dict[int, _Assembly] = {}
        self.partial_started: float | None = None

    def check_timeout(self, now: float) -> None:
        """Raise ProtocolError for a message whose chunks stopped arriving."""
        for message_id, assembly in self.pending.items():
            if now - assembly.started >= self.config.assembly_timeout_s:
                raise ProtocolError(
                    f"Message {message_id} assembly timed out: {len(assembly.chunks)} chunks, {assembly.size} bytes"
                )
        if (
            self.partial_started is not None
            and now - self.partial_started >= self.config.assembly_timeout_s
        ):
            raise ProtocolError(
                f"Partial TCP chunk timed out: {len(self.buffer)} buffered bytes"
            )

    def finish(self) -> None:
        """Raise ProtocolError if the connection ended inside a message."""
        if self.buffer or self.pending:
            raise ProtocolError(
                f"Connection ended mid-message: {len(self.buffer)} buffered bytes, {len(self.pending)} incomplete messages"
            )

    def feed(self, data: bytes, now: float) -> list[bytes]:
        """Add received bytes; return every message they complete, in order.

        TCP reads can split a header or payload, or hold several chunks, so
        incomplete bytes wait for a later feed. Raises ProtocolError for a bad
        header, a conflicting chunk, or a message over the configured limits.
        """
        self.check_timeout(now)
        self.buffer.extend(data)
        result: list[bytes] = []
        consumed = False
        while (chunk := self._next_chunk()) is not None:
            consumed = True
            message = self._add_chunk(*chunk, now)
            if message is not None:
                result.append(message)
        self._note_partial(consumed, now)
        return result

    def _next_chunk(self) -> tuple[int, int, int, bytes] | None:
        """Remove and return the next complete chunk (message ID, index, final
        flag, payload), or None until its bytes have all arrived."""
        if len(self.buffer) < HEADER.size:
            return None
        message_id, index, last, size = HEADER.unpack_from(self.buffer)
        if size > self.config.max_chunk_bytes or last not in (0, 1):
            raise ProtocolError(
                f"Invalid chunk header: message={message_id}, index={index}, last={last}, size={size}, limit={self.config.max_chunk_bytes}"
            )
        if index >= self.config.max_chunks_per_message:
            raise ProtocolError("Chunk index exceeds configured limit")
        if len(self.buffer) < HEADER.size + size:
            return None
        payload = bytes(self.buffer[HEADER.size : HEADER.size + size])
        del self.buffer[: HEADER.size + size]
        return message_id, index, last, payload

    def _add_chunk(
        self, message_id: int, index: int, last: int, payload: bytes, now: float
    ) -> bytes | None:
        """File one chunk under its message; the whole message once its last
        missing chunk arrives, else None. Exact duplicates are ignored."""
        assembly = self.pending.get(message_id)
        if assembly is None:
            if len(self.pending) >= self.config.max_inflight_messages:
                raise ProtocolError("Too many incomplete messages")
            assembly = self.pending[message_id] = _Assembly(now)
        if index in assembly.chunks:
            if assembly.chunks[index] != payload or bool(last) != (
                assembly.last == index
            ):
                raise ProtocolError("Conflicting duplicate chunk")
            return None
        if assembly.last is not None and index > assembly.last:
            raise ProtocolError("Chunk after final index")
        if last:
            if assembly.last is not None or any(i > index for i in assembly.chunks):
                raise ProtocolError("Conflicting final chunk")
            assembly.last = index
        assembly.size += len(payload)
        if assembly.size > self.config.max_message_bytes:
            raise ProtocolError("Message exceeds configured limit")
        assembly.chunks[index] = payload
        # Indexes are nonnegative and bounded by the final index. Once all are
        # present, concatenate in index order even if chunks arrived out of order.
        if assembly.last is None or len(assembly.chunks) != assembly.last + 1:
            return None
        del self.pending[message_id]
        return b"".join(assembly.chunks[i] for i in range(assembly.last + 1))

    def _note_partial(self, consumed: bool, now: float) -> None:
        """Start (or clear) the deadline of a partial chunk left in the buffer.

        A completed old chunk can leave a different partial chunk behind; its
        deadline must not inherit the old chunk's start time during continuous
        video, where the buffer may never become empty.
        """
        if not self.buffer:
            self.partial_started = None
        elif consumed or self.partial_started is None:
            self.partial_started = now
