"""
Vireon Per-Device HMAC-SHA256 Telemetry Authentication & Anti-Replay Protection.

Provides:
- Canonical message serialization over:
  ``f"{device_id}|{seq}|{fault_code}|{health_index:.4f}|{predicted_rul_s_str}"``
  where ``predicted_rul_s_str`` is ``f"{predicted_rul_s:.2f}"`` or ``"-1.00"`` when ``None``.
- Constant-time HMAC-SHA256 signing and verification (``hmac.compare_digest``).
- Thread-safe monotonic sequence tracking (``DeviceReplayTracker``) rejecting ``seq <= last_seq``.
- Environment / JSON / default dev device key registry loading.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

# Default local development / HIL simulation device keys (32-byte hex secrets).
# Override or disable via VIREON_DEVICE_KEYS_JSON / VIREON_DEVICE_KEYS_FILE /
# VIREON_DISABLE_DEV_KEYS=1 in production deployments.
DEFAULT_DEV_DEVICES: Dict[str, str] = {
    "verna-2007-uno-01": "4a6f736875615f566974616c576972655f4465765f4b65795f30315f32303236",
    "verna-2007-hil-sim": "766974616c776972655f68696c5f73696d5f6465765f6b65795f323032365f30",
    "vireon-dev-01": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
}

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

# Alphabetical sklearn `clf.classes_` ordering emitted as uint8_t by the C99 edge model.
MODEL_CLASS_NAMES: Tuple[str, ...] = (
    "healthy",
    "high_contact_resistance",
    "intermittent_open",
    "overload",
    "partial_short",
)


def normalize_fault_code_str(fault_code: Union[str, int]) -> str:
    """Normalize string or non-negative integer fault_code into canonical string form."""
    if isinstance(fault_code, bool):
        raise TelemetryAuthError("fault_code cannot be a boolean")
    if isinstance(fault_code, int):
        if fault_code < 0:
            raise TelemetryAuthError("Numeric fault_code must be non-negative")
        return str(fault_code)
    if isinstance(fault_code, str) and fault_code.strip() and "|" not in fault_code:
        return fault_code.strip()
    raise TelemetryAuthError("fault_code must be a non-empty string without '|' or a non-negative integer")


def resolve_fault_label(fault_code: Union[str, int]) -> str:
    """Resolve numeric C99 model fault_code (0..4) or string regime name to canonical label."""
    if isinstance(fault_code, int) and not isinstance(fault_code, bool):
        if 0 <= fault_code < len(MODEL_CLASS_NAMES):
            return MODEL_CLASS_NAMES[fault_code]
        return f"fault_{fault_code}"
    text = str(fault_code).strip()
    if text.isdigit():
        idx = int(text)
        if 0 <= idx < len(MODEL_CLASS_NAMES):
            return MODEL_CLASS_NAMES[idx]
    return text


class TelemetryAuthError(ValueError):
    """Base error for telemetry authentication and canonical formatting."""


class ReplaySequenceError(TelemetryAuthError):
    """Raised when an incoming sequence number violates monotonic progression."""


@dataclass(frozen=True)
class VerificationResult:
    """Structured outcome of authenticating and replay-checking a telemetry packet."""

    accepted: bool
    status_code: int
    error: Optional[str] = None
    reason: Optional[str] = None
    device_id: Optional[str] = None
    seq: Optional[int] = None
    last_seq: Optional[int] = None
    canonical_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "accepted": self.accepted,
            "verified": self.status_code in (200, 409) and self.error != "invalid_signature",
            "status_code": self.status_code,
        }
        if self.error is not None:
            payload["error"] = self.error
        if self.reason is not None:
            payload["reason"] = self.reason
        if self.device_id is not None:
            payload["device_id"] = self.device_id
        if self.seq is not None:
            payload["seq"] = self.seq
        if self.last_seq is not None:
            payload["last_seq"] = self.last_seq
        return payload


def decode_device_key(raw_key: Union[str, bytes, bytearray]) -> bytes:
    """Decode a hex-encoded or raw byte device secret into key bytes."""
    if isinstance(raw_key, (bytes, bytearray)):
        if len(raw_key) == 0:
            raise TelemetryAuthError("Device key bytes cannot be empty")
        return bytes(raw_key)

    if not isinstance(raw_key, str):
        raise TelemetryAuthError(f"Unsupported device key type: {type(raw_key).__name__}")

    cleaned = raw_key.strip()
    if cleaned.lower().startswith("hex:"):
        cleaned = cleaned[4:].strip()
    elif cleaned.lower().startswith("0x"):
        cleaned = cleaned[2:].strip()

    if not cleaned:
        raise TelemetryAuthError("Device key string cannot be empty")

    if len(cleaned) >= 16 and len(cleaned) % 2 == 0 and all(c in _HEX_CHARS for c in cleaned):
        return bytes.fromhex(cleaned)

    return cleaned.encode("utf-8")


def load_device_registry(
    keys_file: Optional[Union[str, Path]] = None,
    extra_keys: Optional[Mapping[str, Union[str, bytes]]] = None,
    include_dev_defaults: Optional[bool] = None,
) -> Dict[str, bytes]:
    """
    Build a ``{device_id: secret_bytes}`` registry from dev defaults, JSON file, and env vars.

    Precedence (lowest to highest):
    1. ``DEFAULT_DEV_DEVICES`` (unless disabled via ``include_dev_defaults=False`` or
       ``VIREON_DISABLE_DEV_KEYS=1``)
    2. ``VIREON_DEVICE_KEYS_FILE`` environment variable
    3. ``keys_file`` argument
    4. ``VIREON_DEVICE_KEYS_JSON`` environment variable (JSON object or file path)
    5. ``extra_keys`` argument
    """
    if include_dev_defaults is None:
        disable_flag = os.environ.get("VIREON_DISABLE_DEV_KEYS", "").strip().lower()
        include_dev_defaults = disable_flag not in ("1", "true", "yes")

    registry: Dict[str, bytes] = {}
    if include_dev_defaults:
        for dev_id, key_hex in DEFAULT_DEV_DEVICES.items():
            registry[dev_id] = decode_device_key(key_hex)

    def _merge_mapping(mapping: Mapping[str, Any]) -> None:
        source = mapping.get("devices") if isinstance(mapping.get("devices"), Mapping) else mapping
        for dev_id, raw_key in source.items():
            if not isinstance(dev_id, str) or not dev_id.strip():
                continue
            registry[dev_id.strip()] = decode_device_key(raw_key)

    def _load_json_file(path_like: Union[str, Path]) -> None:
        p = Path(path_like)
        if not p.exists():
            raise FileNotFoundError(f"Device key config file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise TelemetryAuthError(f"Device key file {p} must contain a JSON object")
        _merge_mapping(data)

    env_file = os.environ.get("VIREON_DEVICE_KEYS_FILE", "").strip()
    if env_file:
        _load_json_file(env_file)

    if keys_file is not None:
        _load_json_file(keys_file)

    env_json = os.environ.get("VIREON_DEVICE_KEYS_JSON", "").strip()
    if env_json:
        if env_json.startswith("{"):
            parsed = json.loads(env_json)
            if not isinstance(parsed, Mapping):
                raise TelemetryAuthError("VIREON_DEVICE_KEYS_JSON must decode to a JSON object")
            _merge_mapping(parsed)
        else:
            _load_json_file(env_json)

    if extra_keys:
        _merge_mapping(extra_keys)

    return registry


def format_canonical_message(
    device_id: str,
    seq: int,
    fault_code: Union[str, int],
    health_index: float,
    predicted_rul_s: Optional[float] = None,
) -> str:
    """
    Format the canonical telemetry string signed by devices and verified by servers:
    ``f"{device_id}|{seq}|{fault_code}|{health_index:.4f}|{predicted_rul_s_str}"``.
    """
    if not isinstance(device_id, str) or not device_id.strip() or "|" in device_id:
        raise TelemetryAuthError("device_id must be a non-empty string without '|'")
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise TelemetryAuthError("seq must be an integer")
    fault_code_str = normalize_fault_code_str(fault_code)

    hi = float(health_index)
    if not math.isfinite(hi):
        raise TelemetryAuthError("health_index must be finite")

    if predicted_rul_s is None:
        predicted_rul_s_str = "-1.00"
    else:
        rul_val = float(predicted_rul_s)
        if not math.isfinite(rul_val):
            raise TelemetryAuthError("predicted_rul_s must be finite or None")
        predicted_rul_s_str = f"{rul_val:.2f}"

    return f"{device_id}|{seq}|{fault_code_str}|{hi:.4f}|{predicted_rul_s_str}"


def compute_hmac_sha256(key: Union[str, bytes, bytearray], canonical_message: str) -> str:
    """Compute lowercase hexadecimal HMAC-SHA256 digest over ``canonical_message``."""
    key_bytes = decode_device_key(key)
    return hmac.new(key_bytes, canonical_message.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_hmac_sha256(
    key: Union[str, bytes, bytearray],
    canonical_message: str,
    signature_hex: str,
) -> bool:
    """Constant-time verification of a hex-encoded HMAC-SHA256 signature."""
    if not isinstance(signature_hex, str):
        return False
    sig_clean = signature_hex.strip().lower()
    if sig_clean.startswith("sha256="):
        sig_clean = sig_clean[7:].strip()
    if not sig_clean:
        return False

    expected_hex = compute_hmac_sha256(key, canonical_message)
    return hmac.compare_digest(expected_hex.encode("ascii"), sig_clean.encode("utf-8"))


def sign_telemetry_packet(
    device_id: str,
    seq: int,
    fault_code: str,
    health_index: float,
    predicted_rul_s: Optional[float] = None,
    *,
    key: Optional[Union[str, bytes, bytearray]] = None,
    registry: Optional[Mapping[str, Union[str, bytes, bytearray]]] = None,
    extra_fields: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build and HMAC-SHA256 sign a telemetry packet dictionary."""
    if key is None:
        reg = registry if registry is not None else load_device_registry()
        if device_id not in reg:
            raise TelemetryAuthError(f"Unknown device_id '{device_id}' in key registry")
        key = reg[device_id]

    canonical_msg = format_canonical_message(
        device_id=device_id,
        seq=seq,
        fault_code=fault_code,
        health_index=health_index,
        predicted_rul_s=predicted_rul_s,
    )
    signature = compute_hmac_sha256(key, canonical_msg)

    packet: Dict[str, Any] = {}
    if extra_fields:
        packet.update(extra_fields)
    packet.update(
        {
            "device_id": device_id,
            "seq": int(seq),
            "fault_code": fault_code,
            "health_index": float(health_index),
            "predicted_rul_s": float(predicted_rul_s) if predicted_rul_s is not None else None,
            "hmac": signature,
        }
    )
    return packet


class DeviceReplayTracker:
    """
    Thread-safe per-device monotonic sequence tracker to block replay and stale frames.

    Rejects any ``seq < 0`` or ``seq <= last_seq`` for a given ``device_id``.
    """

    def __init__(self, initial_sequences: Optional[Mapping[str, int]] = None) -> None:
        self._lock = threading.Lock()
        self._last_seq: Dict[str, int] = dict(initial_sequences or {})

    def get_last_seq(self, device_id: str) -> Optional[int]:
        """Return the last accepted sequence number for ``device_id``, or ``None``."""
        with self._lock:
            return self._last_seq.get(device_id)

    def check_and_advance(self, device_id: str, seq: int) -> Tuple[bool, Optional[int], str]:
        """
        Atomically validate ``seq > last_seq`` and advance ``last_seq`` if accepted.

        Returns ``(accepted, previous_last_seq, message)``.
        """
        if isinstance(seq, bool) or not isinstance(seq, int):
            return False, self.get_last_seq(device_id), f"Invalid non-integer sequence '{seq}'"
        if seq < 0:
            return False, self.get_last_seq(device_id), f"Negative sequence rejected: seq={seq} < 0"

        with self._lock:
            prev = self._last_seq.get(device_id)
            if prev is not None and seq <= prev:
                return (
                    False,
                    prev,
                    f"Replay/stale sequence rejected for '{device_id}': seq={seq} <= last_seq={prev}",
                )
            self._last_seq[device_id] = seq
            return True, prev, "ok"

    def assert_monotonic(self, device_id: str, seq: int) -> Optional[int]:
        """Validate ``seq > last_seq`` or raise ``ReplaySequenceError``."""
        accepted, prev, msg = self.check_and_advance(device_id, seq)
        if not accepted:
            raise ReplaySequenceError(msg)
        return prev

    def reset(self, device_id: Optional[str] = None) -> None:
        """Clear tracked sequence state for one device or all devices."""
        with self._lock:
            if device_id is None:
                self._last_seq.clear()
            else:
                self._last_seq.pop(device_id, None)


class TelemetryAuthenticator:
    """
    Verifies incoming signed telemetry packets and enforces monotonic anti-replay sequences.

    Security ordering invariant: HMAC verification ALWAYS completes before sequence state is
    mutated, preventing unauthenticated attackers from advancing ``last_seq`` to DoS devices.
    """

    def __init__(
        self,
        registry: Optional[Mapping[str, Union[str, bytes, bytearray]]] = None,
        replay_tracker: Optional[DeviceReplayTracker] = None,
    ) -> None:
        base = registry if registry is not None else load_device_registry()
        self._registry: Dict[str, bytes] = {
            dev_id: decode_device_key(secret) for dev_id, secret in base.items()
        }
        self.replay_tracker = replay_tracker if replay_tracker is not None else DeviceReplayTracker()
        self._lock = threading.Lock()

    @property
    def device_ids(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(self._registry.keys())

    def register_device(self, device_id: str, secret: Union[str, bytes, bytearray]) -> None:
        """Register or update a device secret at runtime."""
        if not isinstance(device_id, str) or not device_id.strip():
            raise TelemetryAuthError("device_id must be a non-empty string")
        with self._lock:
            self._registry[device_id.strip()] = decode_device_key(secret)

    def _get_key(self, device_id: str) -> Optional[bytes]:
        with self._lock:
            return self._registry.get(device_id)

    def verify_packet(
        self,
        payload: Mapping[str, Any],
        header_signature: Optional[str] = None,
        check_replay: bool = True,
    ) -> VerificationResult:
        """
        Validate payload schema, verify per-device HMAC-SHA256, and enforce monotonic ``seq``.

        Status codes:
        - ``200``: Signature valid and sequence accepted.
        - ``400``: Malformed payload / invalid field types.
        - ``401``: Missing/invalid signature or unknown device.
        - ``409``: Replay or stale sequence (``seq <= last_seq`` or ``seq < 0``).
        """
        if not isinstance(payload, Mapping):
            return VerificationResult(
                accepted=False,
                status_code=400,
                error="invalid_payload",
                reason="Payload must be a JSON object",
            )

        sig = (
            payload.get("hmac")
            or payload.get("signature")
            or payload.get("hmac_sha256")
            or header_signature
        )
        if not isinstance(sig, str) or not sig.strip():
            dev_val = payload.get("device_id") if isinstance(payload.get("device_id"), str) else None
            return VerificationResult(
                accepted=False,
                status_code=401,
                error="missing_signature",
                reason="Missing HMAC signature",
                device_id=dev_val,
            )

        device_id = payload.get("device_id")
        if not isinstance(device_id, str) or not device_id.strip() or "|" in device_id:
            return VerificationResult(
                accepted=False,
                status_code=401,
                error="invalid_device_id",
                reason="Missing or invalid device_id",
            )

        key_bytes = self._get_key(device_id)
        if key_bytes is None:
            return VerificationResult(
                accepted=False,
                status_code=401,
                error="unknown_device",
                reason=f"Unknown device_id '{device_id}'",
                device_id=device_id,
            )

        seq_raw = payload.get("seq")
        if isinstance(seq_raw, bool) or not isinstance(seq_raw, int):
            return VerificationResult(
                accepted=False,
                status_code=400,
                error="invalid_seq",
                reason="Field 'seq' must be an integer",
                device_id=device_id,
            )

        try:
            fault_code_str = normalize_fault_code_str(payload.get("fault_code"))
        except TelemetryAuthError:
            return VerificationResult(
                accepted=False,
                status_code=400,
                error="invalid_fault_code",
                reason="Field 'fault_code' must be a non-empty string or non-negative integer",
                device_id=device_id,
                seq=seq_raw,
            )

        hi_raw = payload.get("health_index")
        if isinstance(hi_raw, bool) or not isinstance(hi_raw, (int, float)):
            return VerificationResult(
                accepted=False,
                status_code=400,
                error="invalid_health_index",
                reason="Field 'health_index' must be a number",
                device_id=device_id,
                seq=seq_raw,
            )
        health_index = float(hi_raw)
        if not math.isfinite(health_index):
            return VerificationResult(
                accepted=False,
                status_code=400,
                error="invalid_health_index",
                reason="Field 'health_index' must be finite",
                device_id=device_id,
                seq=seq_raw,
            )

        rul_raw = payload.get("predicted_rul_s")
        predicted_rul_s: Optional[float]
        if rul_raw is None:
            predicted_rul_s = None
        elif isinstance(rul_raw, bool) or not isinstance(rul_raw, (int, float)):
            return VerificationResult(
                accepted=False,
                status_code=400,
                error="invalid_predicted_rul_s",
                reason="Field 'predicted_rul_s' must be a number or null",
                device_id=device_id,
                seq=seq_raw,
            )
        else:
            predicted_rul_s = float(rul_raw)
            if not math.isfinite(predicted_rul_s):
                return VerificationResult(
                    accepted=False,
                    status_code=400,
                    error="invalid_predicted_rul_s",
                    reason="Field 'predicted_rul_s' must be finite",
                    device_id=device_id,
                    seq=seq_raw,
                )

        canonical_msg = format_canonical_message(
            device_id=device_id,
            seq=seq_raw,
            fault_code=fault_code_str,
            health_index=health_index,
            predicted_rul_s=predicted_rul_s,
        )

        # Constant-time HMAC verification BEFORE touching replay tracker state.
        if not verify_hmac_sha256(key_bytes, canonical_msg, sig):
            return VerificationResult(
                accepted=False,
                status_code=401,
                error="invalid_signature",
                reason="HMAC-SHA256 signature verification failed",
                device_id=device_id,
                seq=seq_raw,
                canonical_message=canonical_msg,
            )

        if check_replay:
            ok, prev_seq, reason = self.replay_tracker.check_and_advance(device_id, seq_raw)
            if not ok:
                return VerificationResult(
                    accepted=False,
                    status_code=409,
                    error="replay_detected",
                    reason=reason,
                    device_id=device_id,
                    seq=seq_raw,
                    last_seq=prev_seq,
                    canonical_message=canonical_msg,
                )

        return VerificationResult(
            accepted=True,
            status_code=200,
            reason="verified",
            device_id=device_id,
            seq=seq_raw,
            last_seq=seq_raw,
            canonical_message=canonical_msg,
        )
