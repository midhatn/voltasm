#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Microkernel-inspired fault-containment & exec-time capability sandbox.

Pure-stdlib Linux-native worker supervision and capability enforcement module
harvested from MisaZhu/ewokos microkernel design patterns (core.c, vfsd
driver_async.c, ga10b_pmem.c, cap.c) and mapped cleanly onto native Linux
primitives (pidfd_open, pidfd_send_signal, PR_SET_NO_NEW_PRIVS, RLIMIT_*,
and Landlock LSM) for 72-thread verifier orchestrators (e.g. tree_verifier.py):

  1. Generation-pinned {pid, pidfd, boot_uuid, starttime} worker ownership:
     eliminates PID-reuse signal/kill races and enables safe hot-swap & orphan
     SHM/temp reclamation on worker crash without hijacking live owners.
  2. Circuit-breaker worker health slots: tracks per-worker inflight waits,
     trips `stalled` on timeout/hang, and admits at most one bounded cooldown
     probe before re-admitting traffic so one wedged worker cannot starve a
     72-thread pool.
  3. Declarative exec-time capability policy manifest (cap_policy.json schema
     + enforcer): enforces PR_SET_NO_NEW_PRIVS, RLIMIT_AS/CPU/NOFILE/NPROC/
     FSIZE/CORE, strict env allowlist, optional SHA-256/inode binary pinning,
     and Linux Landlock ABI detection & path-beneath FD pinning at preexec_fn.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import errno
import hashlib
import json
import os
from pathlib import Path
import resource
import select
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


# Linux prctl & syscall numbers (identical on x86_64 and aarch64)
PR_SET_NO_NEW_PRIVS = 38
PR_GET_NO_NEW_PRIVS = 39
SYS_PIDFD_SEND_SIGNAL = 424
SYS_PIDFD_OPEN = 434
SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446

# Linux Landlock UAPI constants (<linux/landlock.h>)
LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
LANDLOCK_RULE_PATH_BENEATH = 1

LANDLOCK_ACCESS_FS_EXECUTE = 1 << 0
LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 4
LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 5
LANDLOCK_ACCESS_FS_MAKE_CHAR = 1 << 6
LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 7
LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 8
LANDLOCK_ACCESS_FS_MAKE_SOCK = 1 << 9
LANDLOCK_ACCESS_FS_MAKE_FIFO = 1 << 10
LANDLOCK_ACCESS_FS_MAKE_BLOCK = 1 << 11
LANDLOCK_ACCESS_FS_MAKE_SYM = 1 << 12
LANDLOCK_ACCESS_FS_REFER = 1 << 13      # ABI >= 2
LANDLOCK_ACCESS_FS_TRUNCATE = 1 << 14   # ABI >= 3

LANDLOCK_FS_ABI1_MASK = (1 << 13) - 1
LANDLOCK_FS_ABI2_MASK = (1 << 14) - 1
LANDLOCK_FS_ABI3_MASK = (1 << 15) - 1

LANDLOCK_RO_DIR_RIGHTS = (
    LANDLOCK_ACCESS_FS_EXECUTE
    | LANDLOCK_ACCESS_FS_READ_FILE
    | LANDLOCK_ACCESS_FS_READ_DIR
)
LANDLOCK_RO_FILE_RIGHTS = (
    LANDLOCK_ACCESS_FS_EXECUTE
    | LANDLOCK_ACCESS_FS_READ_FILE
)
LANDLOCK_RW_FILE_RIGHTS_BASE = (
    LANDLOCK_ACCESS_FS_EXECUTE
    | LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_READ_FILE
)

O_PATH_LINUX = getattr(os, "O_PATH", 0x200000)


class SandboxError(RuntimeError):
    """Base error for sandbox_guard containment and ownership traps."""


class OwnershipConflictError(SandboxError):
    """Attempted to hijack a worker slot whose pinned owner is still alive."""


class RegistryLimitError(SandboxError):
    """Hard DoS limit on total or per-owner worker slots exceeded."""


class CircuitOpenError(SandboxError):
    """Worker health slot circuit breaker is tripped/stalled or saturated."""


class PolicyValidationError(ValueError):
    """Invalid or unsafe declarative cap_policy.json manifest."""


class CapabilityEnforcementError(SandboxError):
    """Kernel capability/Landlock/rlimit enforcement failed closed."""


# ---------------------------------------------------------------------------
# Linux Kernel Primitives (libc ctypes wrappers, zero external deps)
# ---------------------------------------------------------------------------


_LIBC_LOCK = threading.Lock()
_LIBC_SINGLETON: Optional[ctypes.CDLL] = None
_BOOT_UUID_CACHE: Optional[str] = None


def _get_libc() -> Optional[ctypes.CDLL]:
    global _LIBC_SINGLETON
    if sys.platform != "linux":
        return None
    with _LIBC_LOCK:
        if _LIBC_SINGLETON is None:
            _LIBC_SINGLETON = ctypes.CDLL(None, use_errno=True)
            _LIBC_SINGLETON.syscall.restype = ctypes.c_long
            _LIBC_SINGLETON.prctl.restype = ctypes.c_int
        return _LIBC_SINGLETON


def get_boot_uuid() -> str:
    """Return the kernel's per-boot UUID (/proc/sys/kernel/random/boot_id)."""
    global _BOOT_UUID_CACHE
    if _BOOT_UUID_CACHE is not None:
        return _BOOT_UUID_CACHE
    boot_id_path = Path("/proc/sys/kernel/random/boot_id")
    if boot_id_path.is_file():
        val = boot_id_path.read_text(encoding="utf-8").strip()
        if val:
            _BOOT_UUID_CACHE = val
            return val
    _BOOT_UUID_CACHE = str(uuid.uuid4())
    return _BOOT_UUID_CACHE


def read_proc_starttime(pid: int) -> Optional[int]:
    """Read field 22 (starttime in clock ticks) from /proc/<pid>/stat."""
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen == -1:
        return None
    fields = raw[rparen + 2 :].split()
    # After '(comm)', field 3 (state) is index 0; field 22 (starttime) is index 19.
    if len(fields) <= 19:
        return None
    if fields[0] in ("Z", "X", "x"):
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def open_pidfd(pid: int) -> Optional[int]:
    """Open a Linux pidfd for `pid` (returns None if unsupported or ESRCH)."""
    if sys.platform != "linux" or pid <= 0:
        return None
    if hasattr(os, "pidfd_open"):
        try:
            return os.pidfd_open(pid, 0)
        except OSError:
            return None
    libc = _get_libc()
    if libc is None:
        return None
    fd = int(libc.syscall(ctypes.c_long(SYS_PIDFD_OPEN), ctypes.c_int(pid), ctypes.c_uint(0)))
    return fd if fd >= 0 else None


def pidfd_is_exited(pidfd: int) -> bool:
    """Return True iff the process referenced by `pidfd` has exited."""
    p = select.poll()
    p.register(pidfd, select.POLLIN)
    events = p.poll(0)
    return bool(events)


def pidfd_signal(pidfd: int, sig: int) -> bool:
    """Send signal via Linux pidfd_send_signal (immune to PID reuse).

    Returns True if delivered, False if process already exited (ESRCH).
    """
    if hasattr(signal, "pidfd_send_signal"):
        try:
            signal.pidfd_send_signal(pidfd, sig)
            return True
        except ProcessLookupError:
            return False
    libc = _get_libc()
    if libc is None:
        return False
    rc = int(
        libc.syscall(
            ctypes.c_long(SYS_PIDFD_SEND_SIGNAL),
            ctypes.c_int(pidfd),
            ctypes.c_int(sig),
            ctypes.c_void_p(0),
            ctypes.c_uint(0),
        )
    )
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err == errno.ESRCH:
        return False
    raise OSError(err, os.strerror(err))


def detect_landlock_abi() -> int:
    """Detect active Linux Landlock ABI version (0 if unsupported/disabled)."""
    libc = _get_libc()
    if libc is None:
        return 0
    abi = int(
        libc.syscall(
            ctypes.c_long(SYS_LANDLOCK_CREATE_RULESET),
            ctypes.c_void_p(0),
            ctypes.c_size_t(0),
            ctypes.c_uint32(LANDLOCK_CREATE_RULESET_VERSION),
        )
    )
    return abi if abi > 0 else 0


class _LandlockRulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _layout_ = "ms"
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


def _landlock_handled_mask(abi: int) -> int:
    if abi >= 3:
        return LANDLOCK_FS_ABI3_MASK
    if abi == 2:
        return LANDLOCK_FS_ABI2_MASK
    return LANDLOCK_FS_ABI1_MASK


def enforce_no_new_privs() -> None:
    """Set PR_SET_NO_NEW_PRIVS=1 on the current process."""
    libc = _get_libc()
    if libc is None:
        raise CapabilityEnforcementError("PR_SET_NO_NEW_PRIVS requires Linux")
    rc = int(
        libc.prctl(
            ctypes.c_int(PR_SET_NO_NEW_PRIVS),
            ctypes.c_ulong(1),
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
        )
    )
    if rc != 0:
        err = ctypes.get_errno()
        raise CapabilityEnforcementError(f"prctl(PR_SET_NO_NEW_PRIVS) failed: errno={err}")


def enforce_landlock_self(
    read_only_paths: Sequence[str],
    read_write_paths: Sequence[str],
    *,
    best_effort: bool = True,
) -> bool:
    """Apply Linux Landlock filesystem sandboxing to the current process.

    Pins paths via O_PATH|O_CLOEXEC file descriptors (immune to path-string
    spoofing), enforces PR_SET_NO_NEW_PRIVS, and calls landlock_restrict_self.
    Returns True if Landlock was enforced, False if skipped under best_effort.
    """
    abi = detect_landlock_abi()
    if abi <= 0:
        if best_effort:
            return False
        raise CapabilityEnforcementError("Linux Landlock LSM unavailable (ABI=0)")

    libc = _get_libc()
    assert libc is not None
    handled = _landlock_handled_mask(abi)
    attr = _LandlockRulesetAttr(handled_access_fs=handled)
    ruleset_fd = int(
        libc.syscall(
            ctypes.c_long(SYS_LANDLOCK_CREATE_RULESET),
            ctypes.byref(attr),
            ctypes.c_size_t(ctypes.sizeof(attr)),
            ctypes.c_uint32(0),
        )
    )
    if ruleset_fd < 0:
        err = ctypes.get_errno()
        if best_effort and err in (errno.ENOSYS, errno.EOPNOTSUPP):
            return False
        raise CapabilityEnforcementError(f"landlock_create_ruleset failed: errno={err}")

    try:
        rw_file_mask = LANDLOCK_RW_FILE_RIGHTS_BASE | (
            LANDLOCK_ACCESS_FS_TRUNCATE if abi >= 3 else 0
        )
        rules: List[Tuple[str, bool]] = [(p, False) for p in read_only_paths] + [
            (p, True) for p in read_write_paths
        ]
        for path_str, writable in rules:
            if not path_str:
                continue
            try:
                pfd = os.open(path_str, O_PATH_LINUX | os.O_CLOEXEC)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if best_effort:
                    continue
                raise CapabilityEnforcementError(
                    f"landlock open({path_str!r}) failed: {exc}"
                ) from exc
            try:
                st = os.fstat(pfd)
                if stat.S_ISDIR(st.st_mode):
                    rights = handled if writable else (LANDLOCK_RO_DIR_RIGHTS & handled)
                else:
                    rights = (rw_file_mask if writable else LANDLOCK_RO_FILE_RIGHTS) & handled
                rule = _LandlockPathBeneathAttr(allowed_access=rights, parent_fd=pfd)
                rc = int(
                    libc.syscall(
                        ctypes.c_long(SYS_LANDLOCK_ADD_RULE),
                        ctypes.c_int(ruleset_fd),
                        ctypes.c_uint32(LANDLOCK_RULE_PATH_BENEATH),
                        ctypes.byref(rule),
                        ctypes.c_uint32(0),
                    )
                )
                if rc != 0:
                    err = ctypes.get_errno()
                    raise CapabilityEnforcementError(
                        f"landlock_add_rule({path_str!r}) failed: errno={err}"
                    )
            finally:
                os.close(pfd)

        enforce_no_new_privs()
        rc = int(
            libc.syscall(
                ctypes.c_long(SYS_LANDLOCK_RESTRICT_SELF),
                ctypes.c_int(ruleset_fd),
                ctypes.c_uint32(0),
            )
        )
        if rc != 0:
            err = ctypes.get_errno()
            raise CapabilityEnforcementError(f"landlock_restrict_self failed: errno={err}")
        return True
    finally:
        os.close(ruleset_fd)


# ---------------------------------------------------------------------------
# 1. Generation-Pinned {pid, pidfd, boot_uuid} Worker Ownership Registry
# ---------------------------------------------------------------------------


@dataclass
class WorkerHandle:
    """PID-reuse-immune ownership ticket pinned by {pid, pidfd, boot_uuid, starttime}."""

    slot_name: str
    pid: int
    pidfd: Optional[int]
    boot_uuid: str
    starttime_ticks: Optional[int]
    generation: int
    owner_tag: str
    shm_paths: Tuple[Path, ...] = ()
    closed: bool = False

    def is_alive(self) -> bool:
        """Check liveness immune to OS PID recycling."""
        if self.boot_uuid != get_boot_uuid():
            return False
        if self.pidfd is not None and not self.closed:
            if pidfd_is_exited(self.pidfd):
                return False
            # Also verify proc starttime if readable
            if self.starttime_ticks is not None:
                cur = read_proc_starttime(self.pid)
                if cur is None or cur != self.starttime_ticks:
                    return False
            return True
        # Fallback when pidfd unavailable: require exact /proc/<pid>/stat starttime match
        if self.starttime_ticks is not None:
            cur = read_proc_starttime(self.pid)
            return cur is not None and cur == self.starttime_ticks
        if sys.platform == "linux":
            # Never fall back to unpinned os.kill(pid, 0) on Linux (PID reuse risk).
            return False
        try:
            os.kill(self.pid, 0)
            return True
        except OSError:
            return False

    def send_signal(self, sig: int) -> bool:
        """Deliver signal via pidfd (never touches a recycled PID)."""
        if self.boot_uuid != get_boot_uuid():
            return False
        if self.pidfd is not None and not self.closed:
            if pidfd_is_exited(self.pidfd):
                return False
            return pidfd_signal(self.pidfd, sig)
        if not self.is_alive():
            return False
        try:
            os.kill(self.pid, sig)
            return True
        except ProcessLookupError:
            return False

    def terminate_and_wait(self, grace_s: float = 0.5) -> bool:
        """Send SIGTERM then SIGKILL via pidfd if still alive; returns True if exited."""
        if not self.is_alive():
            return True
        self.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + max(0.0, grace_s)
        while time.monotonic() < deadline:
            if not self.is_alive():
                return True
            time.sleep(0.01)
        self.send_signal(signal.SIGKILL)
        kill_deadline = time.monotonic() + 0.5
        while time.monotonic() < kill_deadline:
            if not self.is_alive():
                return True
            time.sleep(0.01)
        return not self.is_alive()

    def reclaim_shm(self) -> List[Path]:
        """Unlink registered SHM/temp files ONLY after proving owner is dead."""
        if self.is_alive():
            raise OwnershipConflictError(
                f"refusing to reclaim SHM of live worker {self.slot_name!r} (pid={self.pid})"
            )
        reclaimed: List[Path] = []
        for p in self.shm_paths:
            try:
                p.unlink()
                reclaimed.append(p)
            except FileNotFoundError:
                pass
        return reclaimed

    def close(self) -> None:
        if not self.closed and self.pidfd is not None:
            try:
                os.close(self.pidfd)
            except OSError:
                pass
            self.pidfd = None
        self.closed = True


class WorkerRegistry:
    """Hot-swappable, hijack-proof worker slot registry (ewokos core.c pattern)."""

    def __init__(self, *, max_workers: int = 72, max_per_owner: int = 16) -> None:
        if max_workers <= 0 or max_per_owner <= 0:
            raise ValueError("registry caps must be positive")
        self.max_workers = max_workers
        self.max_per_owner = max_per_owner
        self._lock = threading.Lock()
        self._slots: Dict[str, WorkerHandle] = {}
        self._gen = 0
        self.reclaimed_shm_count = 0

    def register(
        self,
        slot_name: str,
        pid: int,
        owner_tag: str = "default",
        *,
        shm_paths: Sequence[Path | str] = (),
        boot_uuid: Optional[str] = None,
    ) -> WorkerHandle:
        """Claim or hot-swap a worker slot; rejects hijacking a live owner."""
        if not slot_name or len(slot_name) > 64:
            raise ValueError("slot_name must be 1..64 characters")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ValueError(f"pid must be a positive integer, got {pid!r}")
        paths = tuple(Path(p) for p in shm_paths)
        with self._lock:
            existing = self._slots.get(slot_name)
            if existing is not None:
                if existing.is_alive():
                    raise OwnershipConflictError(
                        f"slot {slot_name!r} is owned by live pid={existing.pid} "
                        f"(gen={existing.generation}); refusing hijack by pid={pid}"
                    )
                reclaimed = existing.reclaim_shm()
                self.reclaimed_shm_count += len(reclaimed)
                existing.close()
                del self._slots[slot_name]

            if len(self._slots) >= self.max_workers:
                self._purge_dead_locked()
            if len(self._slots) >= self.max_workers:
                raise RegistryLimitError(
                    f"worker registry full ({len(self._slots)}/{self.max_workers})"
                )
            owner_cnt = sum(1 for h in self._slots.values() if h.owner_tag == owner_tag)
            if owner_cnt >= self.max_per_owner:
                self._purge_dead_locked()
                owner_cnt = sum(1 for h in self._slots.values() if h.owner_tag == owner_tag)
            if owner_cnt >= self.max_per_owner:
                raise RegistryLimitError(
                    f"owner {owner_tag!r} reached cap ({owner_cnt}/{self.max_per_owner})"
                )

            pfd = open_pidfd(pid)
            st_ticks = read_proc_starttime(pid)
            self._gen += 1
            handle = WorkerHandle(
                slot_name=slot_name,
                pid=pid,
                pidfd=pfd,
                boot_uuid=boot_uuid or get_boot_uuid(),
                starttime_ticks=st_ticks,
                generation=self._gen,
                owner_tag=owner_tag,
                shm_paths=paths,
            )
            self._slots[slot_name] = handle
            return handle

    def get(self, slot_name: str) -> Optional[WorkerHandle]:
        with self._lock:
            return self._slots.get(slot_name)

    def _purge_dead_locked(self) -> List[str]:
        dead: List[str] = []
        for name, h in list(self._slots.items()):
            if not h.is_alive():
                reclaimed = h.reclaim_shm()
                self.reclaimed_shm_count += len(reclaimed)
                h.close()
                del self._slots[name]
                dead.append(name)
        return dead

    def purge_dead(self) -> List[str]:
        """Sweep dead owners, unlink orphaned SHM paths, and close pidfds."""
        with self._lock:
            return self._purge_dead_locked()

    def unregister(self, slot_name: str, generation: Optional[int] = None) -> bool:
        with self._lock:
            h = self._slots.get(slot_name)
            if h is None:
                return False
            if generation is not None and h.generation != generation:
                return False
            h.close()
            del self._slots[slot_name]
            return True

    def close_all(self) -> None:
        with self._lock:
            for h in self._slots.values():
                h.close()
            self._slots.clear()

    def __enter__(self) -> "WorkerRegistry":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close_all()


# ---------------------------------------------------------------------------
# 2. Circuit-Breaker Worker Health Slots (ewokos vfsd/driver_async.c pattern)
# ---------------------------------------------------------------------------


@dataclass
class HealthSnapshot:
    worker_id: str
    state: str  # "CLOSED", "OPEN", "HALF_OPEN"
    inflight: int
    consecutive_stalls: int
    total_calls: int
    total_stalls: int
    total_fast_fails: int
    next_probe_at: float


class _WorkerSlot:
    def __init__(
        self,
        worker_id: str,
        *,
        max_inflight: int,
        stall_threshold: int,
        cooldown_s: float,
        untrusted_zero_wait: bool,
    ) -> None:
        self.worker_id = worker_id
        self.max_inflight = max_inflight
        self.stall_threshold = stall_threshold
        self.cooldown_s = cooldown_s
        self.untrusted_zero_wait = untrusted_zero_wait
        self.inflight = 0
        self.active_leases: set[int] = set()
        self.stalled = False
        self.probe_inflight = False
        self.next_probe_at = 0.0
        self.consecutive_stalls = 0
        self.total_calls = 0
        self.total_stalls = 0
        self.total_fast_fails = 0


@dataclass(frozen=True)
class HealthLease:
    worker_id: str
    is_probe: bool
    acquired_at: float
    lease_id: int = 0


class WorkerHealthPool:
    """Thread-safe circuit-breaker health slots preventing wedged-worker starvation."""

    def __init__(
        self,
        *,
        default_max_inflight: int = 8,
        default_stall_threshold: int = 1,
        default_cooldown_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if default_max_inflight <= 0 or default_stall_threshold <= 0 or default_cooldown_s < 0:
            raise ValueError("invalid WorkerHealthPool configuration")
        self.default_max_inflight = default_max_inflight
        self.default_stall_threshold = default_stall_threshold
        self.default_cooldown_s = default_cooldown_s
        self._clock = clock
        self._lock = threading.Lock()
        self._slots: Dict[str, _WorkerSlot] = {}
        self._next_lease_id = 0

    def configure_worker(
        self,
        worker_id: str,
        *,
        max_inflight: Optional[int] = None,
        stall_threshold: Optional[int] = None,
        cooldown_s: Optional[float] = None,
        untrusted_zero_wait: bool = False,
    ) -> None:
        mi = self.default_max_inflight if max_inflight is None else max_inflight
        st = self.default_stall_threshold if stall_threshold is None else stall_threshold
        cd = self.default_cooldown_s if cooldown_s is None else cooldown_s
        if mi <= 0 or st <= 0 or cd < 0:
            raise ValueError("invalid worker health slot parameters")
        with self._lock:
            existing = self._slots.get(worker_id)
            if existing is not None:
                existing.max_inflight = mi
                existing.stall_threshold = st
                existing.cooldown_s = cd
                existing.untrusted_zero_wait = untrusted_zero_wait
            else:
                self._slots[worker_id] = _WorkerSlot(
                    worker_id,
                    max_inflight=mi,
                    stall_threshold=st,
                    cooldown_s=cd,
                    untrusted_zero_wait=untrusted_zero_wait,
                )

    def _get_or_create_locked(self, worker_id: str) -> _WorkerSlot:
        slot = self._slots.get(worker_id)
        if slot is None:
            slot = _WorkerSlot(
                worker_id,
                max_inflight=self.default_max_inflight,
                stall_threshold=self.default_stall_threshold,
                cooldown_s=self.default_cooldown_s,
                untrusted_zero_wait=False,
            )
            self._slots[worker_id] = slot
        return slot

    def acquire(self, worker_id: str) -> HealthLease:
        """Admit a call or fail fast with CircuitOpenError if stalled/saturated."""
        now = self._clock()
        with self._lock:
            s = self._get_or_create_locked(worker_id)
            if s.stalled:
                if s.untrusted_zero_wait:
                    s.total_fast_fails += 1
                    raise CircuitOpenError(
                        f"worker {worker_id!r} stalled (untrusted zero-wait policy)"
                    )
                if s.probe_inflight or now < s.next_probe_at:
                    s.total_fast_fails += 1
                    raise CircuitOpenError(
                        f"worker {worker_id!r} circuit OPEN (probe_inflight={s.probe_inflight}, "
                        f"retry_in={max(0.0, s.next_probe_at - now):.3f}s)"
                    )
                self._next_lease_id += 1
                lid = self._next_lease_id
                s.probe_inflight = True
                s.active_leases.add(lid)
                s.inflight = len(s.active_leases)
                s.total_calls += 1
                return HealthLease(worker_id=worker_id, is_probe=True, acquired_at=now, lease_id=lid)

            if s.inflight >= s.max_inflight:
                s.total_fast_fails += 1
                raise CircuitOpenError(
                    f"worker {worker_id!r} inflight limit reached ({s.inflight}/{s.max_inflight})"
                )
            if s.untrusted_zero_wait and s.inflight > 0:
                s.total_fast_fails += 1
                raise CircuitOpenError(
                    f"worker {worker_id!r} busy (untrusted zero-wait policy)"
                )
            self._next_lease_id += 1
            lid = self._next_lease_id
            s.active_leases.add(lid)
            s.inflight = len(s.active_leases)
            s.total_calls += 1
            return HealthLease(worker_id=worker_id, is_probe=False, acquired_at=now, lease_id=lid)

    def release(
        self, lease: HealthLease, *, stalled: bool = False, succeeded: Optional[bool] = None
    ) -> None:
        """Release a lease idempotently, updating circuit-breaker state atomically."""
        now = self._clock()
        ok = (not stalled) if succeeded is None else bool(succeeded)
        with self._lock:
            s = self._slots.get(lease.worker_id)
            if s is None or lease.lease_id not in s.active_leases:
                return
            s.active_leases.remove(lease.lease_id)
            s.inflight = len(s.active_leases)
            if lease.is_probe:
                s.probe_inflight = False
            if stalled:
                s.total_stalls += 1
                s.consecutive_stalls += 1
                if lease.is_probe or s.consecutive_stalls >= s.stall_threshold:
                    s.stalled = True
                    s.next_probe_at = now + s.cooldown_s
            elif lease.is_probe:
                if ok:
                    s.consecutive_stalls = 0
                    s.stalled = False
                    s.next_probe_at = 0.0
                else:
                    # Probe raised a non-timeout error (e.g. BrokenPipeError): do NOT close circuit!
                    s.stalled = True
                    s.next_probe_at = now + s.cooldown_s
            elif ok:
                s.consecutive_stalls = 0

    def execute(
        self,
        worker_id: str,
        fn: Callable[..., Any],
        *args: Any,
        stall_exceptions: Tuple[type[BaseException], ...] = (TimeoutError, subprocess.TimeoutExpired),
        **kwargs: Any,
    ) -> Any:
        """Execute `fn` guarded by the worker's circuit-breaker slot."""
        lease = self.acquire(worker_id)
        try:
            res = fn(*args, **kwargs)
        except stall_exceptions:
            self.release(lease, stalled=True, succeeded=False)
            raise
        except BaseException:
            # Non-timeout error does not trip a CLOSED circuit, but never closes a HALF_OPEN probe.
            self.release(lease, stalled=False, succeeded=False)
            raise
        self.release(lease, stalled=False, succeeded=True)
        return res

    def snapshot(self, worker_id: str) -> HealthSnapshot:
        with self._lock:
            s = self._get_or_create_locked(worker_id)
            state = "HALF_OPEN" if s.probe_inflight else ("OPEN" if s.stalled else "CLOSED")
            return HealthSnapshot(
                worker_id=s.worker_id,
                state=state,
                inflight=s.inflight,
                consecutive_stalls=s.consecutive_stalls,
                total_calls=s.total_calls,
                total_stalls=s.total_stalls,
                total_fast_fails=s.total_fast_fails,
                next_probe_at=s.next_probe_at,
            )


# ---------------------------------------------------------------------------
# 3. Declarative Exec-Time Capability Policy Manifest (cap_policy.json)
# ---------------------------------------------------------------------------


CAP_POLICY_SCHEMA_VERSION = 1

_ALLOWED_TOP_KEYS = {
    "schema_version",
    "name",
    "no_new_privs",
    "rlimits",
    "env_allowlist",
    "env_overrides",
    "landlock",
    "pinned_executable_sha256",
}
_ALLOWED_RLIMIT_KEYS = {
    "as_bytes",
    "cpu_seconds",
    "nofile",
    "nproc",
    "fsize_bytes",
    "core_bytes",
}
_ALLOWED_LANDLOCK_KEYS = {
    "enabled",
    "best_effort",
    "read_only_paths",
    "read_write_paths",
}


@dataclass(frozen=True)
class RlimitSpec:
    as_bytes: Optional[int] = 512 * 1024 * 1024
    cpu_seconds: Optional[int] = 5
    nofile: Optional[int] = 64
    nproc: Optional[int] = None
    fsize_bytes: Optional[int] = 16 * 1024 * 1024
    core_bytes: Optional[int] = 0


@dataclass(frozen=True)
class LandlockSpec:
    enabled: bool = True
    best_effort: bool = True
    read_only_paths: Tuple[str, ...] = ("/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache")
    read_write_paths: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CapPolicy:
    """Validated declarative exec-time capability manifest."""

    name: str
    schema_version: int = CAP_POLICY_SCHEMA_VERSION
    no_new_privs: bool = True
    rlimits: RlimitSpec = field(default_factory=RlimitSpec)
    env_allowlist: Tuple[str, ...] = ("PATH", "LANG", "LC_ALL", "PYTHONHASHSEED")
    env_overrides: Tuple[Tuple[str, str], ...] = (("PYTHONDONTWRITEBYTECODE", "1"),)
    landlock: LandlockSpec = field(default_factory=LandlockSpec)
    pinned_executable_sha256: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CapPolicy":
        if not isinstance(data, Mapping):
            raise PolicyValidationError("cap_policy must be a JSON object")
        unknown = set(data.keys()) - _ALLOWED_TOP_KEYS
        if unknown:
            raise PolicyValidationError(f"unknown cap_policy keys: {sorted(unknown)}")
        ver = data.get("schema_version", CAP_POLICY_SCHEMA_VERSION)
        if isinstance(ver, bool) or ver != CAP_POLICY_SCHEMA_VERSION:
            raise PolicyValidationError(f"unsupported schema_version={ver}")
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            raise PolicyValidationError("cap_policy.name must be a non-empty string")
        no_new_privs = data.get("no_new_privs", True)
        if not isinstance(no_new_privs, bool):
            raise PolicyValidationError("no_new_privs must be boolean")

        rl_raw = data.get("rlimits", {})
        if not isinstance(rl_raw, Mapping):
            raise PolicyValidationError("rlimits must be an object")
        bad_rl = set(rl_raw.keys()) - _ALLOWED_RLIMIT_KEYS
        if bad_rl:
            raise PolicyValidationError(f"unknown rlimits keys: {sorted(bad_rl)}")
        rl_kwargs: Dict[str, Optional[int]] = {}
        for k in _ALLOWED_RLIMIT_KEYS:
            if k in rl_raw:
                v = rl_raw[k]
                if v is not None:
                    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                        raise PolicyValidationError(f"rlimits.{k} must be non-negative int or null")
                rl_kwargs[k] = v
        rlimits = RlimitSpec(**rl_kwargs)

        allow_raw = data.get("env_allowlist", ["PATH", "LANG", "LC_ALL", "PYTHONHASHSEED"])
        if not isinstance(allow_raw, list) or not all(isinstance(x, str) and x for x in allow_raw):
            raise PolicyValidationError("env_allowlist must be a list of non-empty strings")

        over_raw = data.get("env_overrides", {"PYTHONDONTWRITEBYTECODE": "1"})
        if not isinstance(over_raw, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in over_raw.items()
        ):
            raise PolicyValidationError("env_overrides must be a dict[str, str]")

        ll_raw = data.get("landlock", {})
        if not isinstance(ll_raw, Mapping):
            raise PolicyValidationError("landlock must be an object")
        bad_ll = set(ll_raw.keys()) - _ALLOWED_LANDLOCK_KEYS
        if bad_ll:
            raise PolicyValidationError(f"unknown landlock keys: {sorted(bad_ll)}")
        ll_en = ll_raw.get("enabled", True)
        ll_be = ll_raw.get("best_effort", True)
        if not isinstance(ll_en, bool) or not isinstance(ll_be, bool):
            raise PolicyValidationError("landlock.enabled and best_effort must be boolean")
        ro_raw = ll_raw.get("read_only_paths", list(LandlockSpec().read_only_paths))
        rw_raw = ll_raw.get("read_write_paths", [])
        for field_name, lst in (("read_only_paths", ro_raw), ("read_write_paths", rw_raw)):
            if not isinstance(lst, list) or not all(
                isinstance(p, str) and p.startswith("/") and "\x00" not in p for p in lst
            ):
                raise PolicyValidationError(
                    f"landlock.{field_name} must be a list of NUL-free absolute POSIX paths"
                )
        if ll_en and not no_new_privs:
            raise PolicyValidationError(
                "landlock.enabled=True requires no_new_privs=True"
            )
        landlock = LandlockSpec(
            enabled=ll_en,
            best_effort=ll_be,
            read_only_paths=tuple(ro_raw),
            read_write_paths=tuple(rw_raw),
        )

        pin = data.get("pinned_executable_sha256")
        if pin is not None:
            if not isinstance(pin, str) or len(pin) != 64 or any(c not in "0123456789abcdef" for c in pin.lower()):
                raise PolicyValidationError("pinned_executable_sha256 must be a 64-hex SHA-256")
            pin = pin.lower()

        return cls(
            name=name.strip(),
            schema_version=ver,
            no_new_privs=no_new_privs,
            rlimits=rlimits,
            env_allowlist=tuple(allow_raw),
            env_overrides=tuple(sorted(over_raw.items())),
            landlock=landlock,
            pinned_executable_sha256=pin,
        )

    @classmethod
    def from_json_file(cls, path: Path | str) -> "CapPolicy":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "no_new_privs": self.no_new_privs,
            "rlimits": {
                "as_bytes": self.rlimits.as_bytes,
                "cpu_seconds": self.rlimits.cpu_seconds,
                "nofile": self.rlimits.nofile,
                "nproc": self.rlimits.nproc,
                "fsize_bytes": self.rlimits.fsize_bytes,
                "core_bytes": self.rlimits.core_bytes,
            },
            "env_allowlist": list(self.env_allowlist),
            "env_overrides": dict(self.env_overrides),
            "landlock": {
                "enabled": self.landlock.enabled,
                "best_effort": self.landlock.best_effort,
                "read_only_paths": list(self.landlock.read_only_paths),
                "read_write_paths": list(self.landlock.read_write_paths),
            },
            "pinned_executable_sha256": self.pinned_executable_sha256,
        }

    def build_clean_env(self, base_env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        src = os.environ if base_env is None else base_env
        clean: Dict[str, str] = {}
        for k in self.env_allowlist:
            if k in src:
                clean[k] = src[k]
        for k, v in self.env_overrides:
            clean[k] = v
        return clean

    def verify_executable(
        self, exe_path: Path | str, *, search_path: Optional[str] = None
    ) -> Path:
        raw_str = str(exe_path)
        candidate = Path(raw_str)
        if not candidate.exists() and os.sep not in raw_str:
            found = shutil.which(raw_str, path=search_path)
            if found is None:
                raise CapabilityEnforcementError(f"executable not found: {raw_str!r}")
            candidate = Path(found)
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise CapabilityEnforcementError(f"executable not found: {raw_str!r}") from exc
        if self.pinned_executable_sha256 is None:
            return resolved
        h = hashlib.sha256()
        with resolved.open("rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        digest = h.hexdigest().lower()
        if digest != self.pinned_executable_sha256:
            raise CapabilityEnforcementError(
                f"executable SHA-256 mismatch for {resolved}: got {digest}, "
                f"expected {self.pinned_executable_sha256}"
            )
        return resolved

    def make_preexec_fn(self) -> Callable[[], None]:
        """Build a fork-safe preexec_fn enforcing Landlock, NNP, and RLIMITs."""
        # Pre-warm libc handle in parent so forked child never contends on _LIBC_LOCK.
        _get_libc()
        rlimit_pairs: List[Tuple[int, int]] = []
        mapping = (
            ("as_bytes", "RLIMIT_AS"),
            ("cpu_seconds", "RLIMIT_CPU"),
            ("nofile", "RLIMIT_NOFILE"),
            ("nproc", "RLIMIT_NPROC"),
            ("fsize_bytes", "RLIMIT_FSIZE"),
            ("core_bytes", "RLIMIT_CORE"),
        )
        for attr_name, res_name in mapping:
            val = getattr(self.rlimits, attr_name)
            if val is not None and hasattr(resource, res_name):
                rlimit_pairs.append((getattr(resource, res_name), val))

        want_nnp = self.no_new_privs
        ll = self.landlock
        ro_paths = ll.read_only_paths
        rw_paths = ll.read_write_paths

        def _apply() -> None:
            # Apply Landlock before lowering RLIMIT_NOFILE so opening O_PATH FDs cannot EMFILE.
            if ll.enabled:
                enforce_landlock_self(ro_paths, rw_paths, best_effort=ll.best_effort)
            if want_nnp:
                enforce_no_new_privs()
            for res_id, limit_val in rlimit_pairs:
                cur_soft, cur_hard = resource.getrlimit(res_id)
                eff_hard = limit_val if cur_hard == resource.RLIM_INFINITY else min(limit_val, cur_hard)
                eff_soft = min(limit_val, eff_hard)
                resource.setrlimit(res_id, (eff_soft, eff_hard))

        return _apply


@dataclass(frozen=True)
class SandboxedRunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_s: float
    landlock_abi: int
    pid: int


def run_sandboxed_subprocess(
    argv: Sequence[str],
    policy: CapPolicy,
    *,
    cwd: Optional[Path | str] = None,
    timeout_s: float = 5.0,
    registry: Optional[WorkerRegistry] = None,
    slot_name: Optional[str] = None,
    owner_tag: str = "sandbox",
    shm_paths: Sequence[Path | str] = (),
    base_env: Optional[Mapping[str, str]] = None,
) -> SandboxedRunResult:
    """Launch a subprocess under `policy` with optional pidfd registry tracking."""
    if not argv:
        raise ValueError("argv must be non-empty")
    clean_env = policy.build_clean_env(base_env)
    pinned_exec: Optional[str] = None
    if policy.pinned_executable_sha256 is not None:
        pinned_exec = str(policy.verify_executable(argv[0], search_path=clean_env.get("PATH")))

    preexec = policy.make_preexec_fn() if sys.platform == "linux" else None
    t0 = time.monotonic()
    proc = subprocess.Popen(
        list(argv),
        executable=pinned_exec,
        cwd=str(cwd) if cwd is not None else None,
        env=clean_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        shell=False,
        start_new_session=True,
        preexec_fn=preexec,
    )
    handle: Optional[WorkerHandle] = None
    if registry is not None and slot_name is not None:
        try:
            handle = registry.register(slot_name, proc.pid, owner_tag, shm_paths=shm_paths)
        except BaseException:
            # Never leak a spawned child or open pipes if slot registration fails!
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            raise
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        if handle is not None:
            handle.terminate_and_wait(grace_s=0.1)
        # Also kill entire session group before reaping proc.pid so no grandchild leaks.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        stdout, stderr = proc.communicate()
        if handle is not None and handle.shm_paths:
            reclaimed = handle.reclaim_shm()
            if registry is not None:
                with registry._lock:
                    registry.reclaimed_shm_count += len(reclaimed)
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        raise
    finally:
        if registry is not None and handle is not None:
            registry.unregister(handle.slot_name, generation=handle.generation)
    elapsed = time.monotonic() - t0
    return SandboxedRunResult(
        returncode=proc.returncode if proc.returncode is not None else -9,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        elapsed_s=elapsed,
        landlock_abi=detect_landlock_abi(),
        pid=proc.pid,
    )


__all__ = [
    "PR_SET_NO_NEW_PRIVS",
    "PR_GET_NO_NEW_PRIVS",
    "CAP_POLICY_SCHEMA_VERSION",
    "SandboxError",
    "OwnershipConflictError",
    "RegistryLimitError",
    "CircuitOpenError",
    "PolicyValidationError",
    "CapabilityEnforcementError",
    "get_boot_uuid",
    "read_proc_starttime",
    "open_pidfd",
    "pidfd_is_exited",
    "pidfd_signal",
    "detect_landlock_abi",
    "enforce_no_new_privs",
    "enforce_landlock_self",
    "WorkerHandle",
    "WorkerRegistry",
    "HealthSnapshot",
    "HealthLease",
    "WorkerHealthPool",
    "RlimitSpec",
    "LandlockSpec",
    "CapPolicy",
    "SandboxedRunResult",
    "run_sandboxed_subprocess",
]
