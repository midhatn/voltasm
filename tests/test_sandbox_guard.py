#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit, live-Linux-kernel, and adversarial concurrency tests for tools/sandbox_guard.py.

Verifies:
  1. Generation-pinned {pid, pidfd, boot_uuid, starttime} WorkerRegistry:
     - Live subprocess ownership registration & hijack rejection (OwnershipConflictError).
     - Clean hot-swap takeover and orphaned SHM file reclamation after crash/exit.
     - Refusal to reclaim SHM of a live worker.
     - PID-reuse immunity (dead pidfd / mismatched boot_uuid / mismatched starttime).
     - Hard DoS registry caps (max_workers, max_per_owner -> RegistryLimitError).
  2. Circuit-breaker WorkerHealthPool:
     - CLOSED -> OPEN transition on stall/timeout; fast-fail with CircuitOpenError.
     - Bounded cooldown admitting strictly ONE HALF_OPEN probe even under high
       thread contention; re-trip on probe failure; recovery on probe success.
     - 72-thread stress test proving one wedged worker cannot starve healthy threads.
     - untrusted_zero_wait policy enforcement.
  3. Declarative CapPolicy (cap_policy.json schema v1) + live Linux subprocess tests:
     - Strict schema validation (rejects unknown keys, bad schema, relative paths,
       negative rlimits, malformed SHA-256).
     - Live PR_SET_NO_NEW_PRIVS (NoNewPrivs: 1 in /proc/self/status).
     - Live RLIMIT_AS, RLIMIT_CPU, RLIMIT_NOFILE, RLIMIT_FSIZE, RLIMIT_CORE.
     - Live environment allowlist scrubbing + env overrides.
     - Live Linux Landlock LSM enforcement (when ABI >= 1): allowed R/W temp dir
       succeeds while reading/writing unauthorized sibling file or symlink escape
       fails with PermissionError (EACCES).
     - Live SHA-256 executable pinning (accepts exact hash, rejects tampered hash).
     - Live timeout termination leaving zero leaked child processes.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

STAGE_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE_ROOT))

from tools.sandbox_guard import (
    CapPolicy,
    CapabilityEnforcementError,
    CircuitOpenError,
    LandlockSpec,
    OwnershipConflictError,
    PolicyValidationError,
    RegistryLimitError,
    RlimitSpec,
    WorkerHandle,
    WorkerHealthPool,
    WorkerRegistry,
    detect_landlock_abi,
    get_boot_uuid,
    run_sandboxed_subprocess,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.resolve(strict=True).open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


class TestWorkerOwnershipRegistry(unittest.TestCase):
    def test_live_registration_hijack_rejection_and_crash_hotswap_shm_reclaim(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shm_file = Path(td) / "worker_slot_0.shm"
            shm_file.write_bytes(b"stale-shm-payload")

            p1 = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            p2 = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                with WorkerRegistry(max_workers=8, max_per_owner=4) as reg:
                    h1 = reg.register("verifier-0", p1.pid, "pool-a", shm_paths=[shm_file])
                    self.assertTrue(h1.is_alive())
                    self.assertEqual(h1.generation, 1)
                    if sys.platform == "linux":
                        self.assertIsNotNone(h1.pidfd)
                        self.assertIsNotNone(h1.starttime_ticks)

                    # Refusing to hijack live owner
                    with self.assertRaises(OwnershipConflictError):
                        reg.register("verifier-0", p2.pid, "pool-b")

                    # Refusing to unlink SHM while owner is still alive
                    with self.assertRaises(OwnershipConflictError):
                        h1.reclaim_shm()
                    self.assertTrue(shm_file.exists())

                    # Kill p1 cleanly via pidfd, reap, then hot-swap slot to p2
                    self.assertTrue(h1.terminate_and_wait(grace_s=0.2))
                    p1.wait(timeout=2.0)
                    self.assertFalse(h1.is_alive())
                    self.assertFalse(h1.send_signal(signal.SIGKILL))

                    h2 = reg.register("verifier-0", p2.pid, "pool-b")
                    self.assertEqual(h2.generation, 2)
                    self.assertTrue(h2.is_alive())
                    # Orphaned SHM of dead owner automatically reclaimed on hot-swap
                    self.assertFalse(shm_file.exists())
                    self.assertEqual(reg.reclaimed_shm_count, 1)

                    # Stale generation unregister is ignored
                    self.assertFalse(reg.unregister("verifier-0", generation=1))
                    self.assertIsNotNone(reg.get("verifier-0"))
                    self.assertTrue(reg.unregister("verifier-0", generation=2))
            finally:
                for p in (p1, p2):
                    if p.poll() is None:
                        p.kill()
                        p.wait(timeout=2.0)

    def test_pid_reuse_immunity_on_boot_uuid_and_starttime_mismatch(self) -> None:
        my_pid = os.getpid()
        # Mismatched boot UUID -> treated as dead even though my_pid is alive!
        stale_boot = WorkerHandle(
            slot_name="stale-boot",
            pid=my_pid,
            pidfd=None,
            boot_uuid="00000000-0000-4000-8000-000000000000",
            starttime_ticks=1,
            generation=1,
            owner_tag="old",
        )
        self.assertFalse(stale_boot.is_alive())
        self.assertFalse(stale_boot.send_signal(signal.SIGKILL))

        # Same boot UUID, wrong starttime_ticks (simulating recycled PID!)
        recycled = WorkerHandle(
            slot_name="recycled",
            pid=my_pid,
            pidfd=None,
            boot_uuid=get_boot_uuid(),
            starttime_ticks=999_999_999_999,
            generation=2,
            owner_tag="old",
        )
        self.assertFalse(recycled.is_alive())
        self.assertFalse(recycled.send_signal(signal.SIGKILL))

        # Unpinned handle on Linux (both pidfd=None and starttime_ticks=None) must fail closed
        if sys.platform == "linux":
            unpinned = WorkerHandle(
                slot_name="unpinned",
                pid=my_pid,
                pidfd=None,
                boot_uuid=get_boot_uuid(),
                starttime_ticks=None,
                generation=3,
                owner_tag="old",
            )
            self.assertFalse(unpinned.is_alive())

    def test_registry_dos_caps_enforced(self) -> None:
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for _ in range(4)
        ]
        try:
            with WorkerRegistry(max_workers=3, max_per_owner=2) as reg:
                reg.register("w0", procs[0].pid, "owner-a")
                reg.register("w1", procs[1].pid, "owner-a")
                # Per-owner cap (2) exceeded
                with self.assertRaises(RegistryLimitError):
                    reg.register("w2", procs[2].pid, "owner-a")
                # Different owner allowed up to total cap (3)
                reg.register("w2", procs[2].pid, "owner-b")
                # Global cap (3) exceeded
                with self.assertRaises(RegistryLimitError):
                    reg.register("w3", procs[3].pid, "owner-c")
                # Non-positive / bool PIDs rejected
                for bad_pid in (-1, 0, False):
                    with self.assertRaises(ValueError):
                        reg.register("bad-pid", bad_pid, "owner-c")
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=2.0)


class TestCircuitBreakerHealthPool(unittest.TestCase):
    def test_circuit_breaker_lifecycle_and_single_probe(self) -> None:
        now = [100.0]
        pool = WorkerHealthPool(
            default_max_inflight=2,
            default_stall_threshold=1,
            default_cooldown_s=5.0,
            clock=lambda: now[0],
        )

        # Normal CLOSED execution
        self.assertEqual(pool.execute("w0", lambda x: x + 1, 41), 42)
        self.assertEqual(pool.snapshot("w0").state, "CLOSED")

        # Non-timeout ValueError does NOT trip circuit breaker
        with self.assertRaises(ValueError):
            pool.execute("w0", lambda: (_ for _ in ()).throw(ValueError("bad input")))
        self.assertEqual(pool.snapshot("w0").state, "CLOSED")

        # Timeout trips circuit breaker to OPEN
        with self.assertRaises(TimeoutError):
            pool.execute("w0", lambda: (_ for _ in ()).throw(TimeoutError("wedged")))
        snap = pool.snapshot("w0")
        self.assertEqual(snap.state, "OPEN")
        self.assertEqual(snap.total_stalls, 1)

        # Fast-fails during cooldown
        now[0] = 102.0
        with self.assertRaises(CircuitOpenError):
            pool.acquire("w0")
        self.assertEqual(pool.snapshot("w0").total_fast_fails, 1)

        # Cooldown expires -> admits strictly ONE HALF_OPEN probe
        now[0] = 105.0
        probe = pool.acquire("w0")
        self.assertTrue(probe.is_probe)
        self.assertEqual(pool.snapshot("w0").state, "HALF_OPEN")
        with self.assertRaises(CircuitOpenError):
            pool.acquire("w0")

        # Probe fails -> re-trips OPEN for another cooldown
        pool.release(probe, stalled=True)
        self.assertEqual(pool.snapshot("w0").state, "OPEN")
        now[0] = 109.9
        with self.assertRaises(CircuitOpenError):
            pool.acquire("w0")

        # Cooldown expires again -> probe succeeds -> CLOSED
        now[0] = 110.0
        probe2 = pool.acquire("w0")
        self.assertTrue(probe2.is_probe)
        pool.release(probe2, stalled=False)
        self.assertEqual(pool.snapshot("w0").state, "CLOSED")
        self.assertEqual(pool.snapshot("w0").consecutive_stalls, 0)

    def test_72_thread_starvation_immunity_and_probe_race(self) -> None:
        now = [1000.0]
        pool = WorkerHealthPool(
            default_max_inflight=72,
            default_stall_threshold=1,
            default_cooldown_s=10.0,
            clock=lambda: now[0],
        )

        # Trip worker-wedged immediately
        lease = pool.acquire("worker-wedged")
        pool.release(lease, stalled=True)

        # 72 threads hammer both wedged and healthy workers simultaneously
        barrier = threading.Barrier(72)
        fast_fails = [0]
        healthy_ok = [0]
        lock = threading.Lock()

        def worker_fn(idx: int) -> None:
            barrier.wait()
            if idx < 36:
                try:
                    pool.acquire("worker-wedged")
                except CircuitOpenError:
                    with lock:
                        fast_fails[0] += 1
            else:
                res = pool.execute("worker-healthy", lambda v: v * 2, idx)
                if res == idx * 2:
                    with lock:
                        healthy_ok[0] += 1

        t0 = time.monotonic()
        threads = [threading.Thread(target=worker_fn, args=(i,)) for i in range(72)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
        elapsed = time.monotonic() - t0
        self.assertEqual(fast_fails[0], 36)
        self.assertEqual(healthy_ok[0], 36)
        self.assertLess(elapsed, 2.0)

        # Now advance clock past cooldown and race 72 threads for the HALF_OPEN probe:
        # STRICTLY ONE thread must acquire the probe, 71 must get CircuitOpenError!
        now[0] = 1011.0
        race_barrier = threading.Barrier(72)
        acquired_probes: list[int] = []
        race_rejects = [0]

        def probe_racer(idx: int) -> None:
            race_barrier.wait()
            try:
                l = pool.acquire("worker-wedged")
                with lock:
                    acquired_probes.append(idx)
                time.sleep(0.02)
                pool.release(l, stalled=False)
            except CircuitOpenError:
                with lock:
                    race_rejects[0] += 1

        racers = [threading.Thread(target=probe_racer, args=(i,)) for i in range(72)]
        for t in racers:
            t.start()
        for t in racers:
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(len(acquired_probes), 1)
        self.assertEqual(race_rejects[0], 71)
        self.assertEqual(pool.snapshot("worker-wedged").state, "CLOSED")

    def test_untrusted_zero_wait_and_invalid_config(self) -> None:
        pool = WorkerHealthPool()
        pool.configure_worker("untrusted", max_inflight=4, untrusted_zero_wait=True)
        l1 = pool.acquire("untrusted")
        # Second concurrent caller rejected immediately even though max_inflight=4
        with self.assertRaises(CircuitOpenError):
            pool.acquire("untrusted")
        pool.release(l1, stalled=True)
        # Stalled untrusted worker never re-probes
        with self.assertRaises(CircuitOpenError):
            pool.acquire("untrusted")
        with self.assertRaises(ValueError):
            pool.configure_worker("bad", max_inflight=0)

    def test_probe_non_timeout_failure_stays_open_and_double_release_is_idempotent(self) -> None:
        now = [200.0]
        pool = WorkerHealthPool(default_max_inflight=2, default_cooldown_s=5.0, clock=lambda: now[0])
        # Double-release must NOT decrement another active caller's inflight count
        la = pool.acquire("w-idemp")
        lb = pool.acquire("w-idemp")
        pool.release(la)
        pool.release(la)
        self.assertEqual(pool.snapshot("w-idemp").inflight, 1)
        # Reconfiguring while active preserves inflight count
        pool.configure_worker("w-idemp", max_inflight=4, cooldown_s=5.0)
        self.assertEqual(pool.snapshot("w-idemp").inflight, 1)
        pool.release(lb)
        self.assertEqual(pool.snapshot("w-idemp").inflight, 0)

        # Trip circuit OPEN, expire cooldown, fail HALF_OPEN probe with BrokenPipeError -> MUST stay OPEN!
        l0 = pool.acquire("w-probe")
        pool.release(l0, stalled=True)
        now[0] = 210.0
        with self.assertRaises(BrokenPipeError):
            pool.execute("w-probe", lambda: (_ for _ in ()).throw(BrokenPipeError("dead pipe")))
        self.assertEqual(pool.snapshot("w-probe").state, "OPEN")
        with self.assertRaises(CircuitOpenError):
            pool.acquire("w-probe")


class TestCapPolicyValidationAndLiveLinuxSandbox(unittest.TestCase):
    def test_cap_policy_json_roundtrip_and_negative_validation(self) -> None:
        raw = {
            "schema_version": 1,
            "name": "tree_verifier_worker",
            "no_new_privs": True,
            "rlimits": {
                "as_bytes": 536870912,
                "cpu_seconds": 4,
                "nofile": 64,
                "fsize_bytes": 1048576,
                "core_bytes": 0,
            },
            "env_allowlist": ["PATH", "LANG"],
            "env_overrides": {"PYTHONDONTWRITEBYTECODE": "1"},
            "landlock": {
                "enabled": True,
                "best_effort": False,
                "read_only_paths": ["/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache"],
                "read_write_paths": ["/tmp"],
            },
            "pinned_executable_sha256": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cap_policy.json"
            p.write_text(json.dumps(raw), encoding="utf-8")
            pol = CapPolicy.from_json_file(p)
            self.assertEqual(pol.name, "tree_verifier_worker")
            self.assertEqual(CapPolicy.from_dict(pol.to_dict()), pol)

        # Negative validation traps
        bad_cases = [
            {**raw, "unknown_key": 1},
            {**raw, "schema_version": 99},
            {**raw, "name": "   "},
            {**raw, "no_new_privs": "yes"},
            {**raw, "rlimits": {"cpu_seconds": -1}},
            {**raw, "rlimits": {"cpu_seconds": True}},
            {**raw, "rlimits": {"bogus_limit": 10}},
            {**raw, "landlock": {"read_only_paths": ["relative/path"]}},
            {**raw, "landlock": {"read_only_paths": ["/usr\x00/evil"]}},
            {**raw, "no_new_privs": False, "landlock": {"enabled": True}},
            {**raw, "pinned_executable_sha256": "not-a-sha256"},
        ]
        for bad in bad_cases:
            with self.assertRaises(PolicyValidationError, msg=f"should reject {bad}"):
                CapPolicy.from_dict(bad)

    def test_live_nnp_rlimits_env_scrubbing_and_sha256_pinning(self) -> None:
        py_exe = Path(sys.executable).resolve(strict=True)
        py_sha = _sha256_file(py_exe)
        pol = CapPolicy(
            name="live_nnp_rlimit_test",
            no_new_privs=True,
            rlimits=RlimitSpec(
                as_bytes=1024 * 1024 * 1024,
                cpu_seconds=5,
                nofile=48,
                fsize_bytes=4 * 1024 * 1024,
                core_bytes=0,
            ),
            env_allowlist=("PATH",),
            env_overrides=(("PYTHONDONTWRITEBYTECODE", "1"), ("SANDBOX_TAG", "sealed")),
            landlock=LandlockSpec(enabled=False),
            pinned_executable_sha256=py_sha,
        )

        probe_script = (
            "import json, os, resource\n"
            "nnp = None\n"
            "with open('/proc/self/status', 'r', encoding='utf-8') as f:\n"
            "    for line in f:\n"
            "        if line.startswith('NoNewPrivs:'):\n"
            "            nnp = line.split(':', 1)[1].strip()\n"
            "print(json.dumps({\n"
            "    'nnp': nnp,\n"
            "    'nofile': list(resource.getrlimit(resource.RLIMIT_NOFILE)),\n"
            "    'cpu': list(resource.getrlimit(resource.RLIMIT_CPU)),\n"
            "    'core': list(resource.getrlimit(resource.RLIMIT_CORE)),\n"
            "    'fsize': list(resource.getrlimit(resource.RLIMIT_FSIZE)),\n"
            "    'secret_present': 'SUPER_SECRET_LEAK' in os.environ,\n"
            "    'sandbox_tag': os.environ.get('SANDBOX_TAG'),\n"
            "}))\n"
        )
        dirty_env = dict(os.environ)
        dirty_env["SUPER_SECRET_LEAK"] = "do-not-pass-to-child"
        res = run_sandboxed_subprocess(
            [str(py_exe), "-c", probe_script],
            pol,
            timeout_s=5.0,
            base_env=dirty_env,
        )
        self.assertEqual(res.returncode, 0, f"stderr={res.stderr}")
        self.assertFalse(res.timed_out)
        data = json.loads(res.stdout)
        self.assertEqual(data["nnp"], "1")
        self.assertLessEqual(data["nofile"][0], 48)
        self.assertLessEqual(data["nofile"][1], 48)
        self.assertLessEqual(data["cpu"][0], 5)
        self.assertEqual(data["core"], [0, 0])
        self.assertLessEqual(data["fsize"][0], 4 * 1024 * 1024)
        self.assertFalse(data["secret_present"])
        self.assertEqual(data["sandbox_tag"], "sealed")

        # Tampered SHA-256 fails closed BEFORE spawning subprocess
        bad_pin = CapPolicy(
            name="bad_pin",
            pinned_executable_sha256="0" * 64,
            landlock=LandlockSpec(enabled=False),
        )
        with self.assertRaises(CapabilityEnforcementError):
            run_sandboxed_subprocess([str(py_exe), "-c", "print(1)"], bad_pin)

    def test_live_linux_landlock_allows_scoped_rw_and_denies_secret_and_symlink_escape(self) -> None:
        abi = detect_landlock_abi()
        self.assertGreaterEqual(abi, 1, "expected live Linux Landlock ABI >= 1 in WSL/CI")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            allowed_dir = root / "allowed"
            forbidden_dir = root / "forbidden"
            allowed_dir.mkdir()
            forbidden_dir.mkdir()

            secret_file = forbidden_dir / "secret.txt"
            secret_file.write_text("top-secret-token", encoding="utf-8")
            # Adversarial symlink inside allowed_dir pointing out to forbidden_dir/secret.txt
            escape_link = allowed_dir / "escape_link"
            escape_link.symlink_to(secret_file)

            py_exe = Path(sys.executable).resolve(strict=True)
            pol = CapPolicy(
                name="live_landlock_test",
                no_new_privs=True,
                rlimits=RlimitSpec(as_bytes=1024 * 1024 * 1024, cpu_seconds=5, nofile=64),
                landlock=LandlockSpec(
                    enabled=True,
                    best_effort=False,
                    read_only_paths=(
                        "/usr",
                        "/lib",
                        "/lib64",
                        "/bin",
                        "/etc/ld.so.cache",
                        str(py_exe.parent),
                    ),
                    read_write_paths=(str(allowed_dir),),
                ),
            )

            script = (
                "import json, pathlib\n"
                f"allowed = pathlib.Path({str(allowed_dir)!r})\n"
                f"secret = pathlib.Path({str(secret_file)!r})\n"
                f"escape = pathlib.Path({str(escape_link)!r})\n"
                "ok_file = allowed / 'work.txt'\n"
                "ok_file.write_text('allowed-ok', encoding='utf-8')\n"
                "read_back = ok_file.read_text(encoding='utf-8')\n"
                "out = {'read_back': read_back}\n"
                "for label, target in (('direct', secret), ('symlink', escape), ('dotdot', allowed / '..' / 'forbidden' / 'secret.txt')):\n"
                "    try:\n"
                "        target.read_text(encoding='utf-8')\n"
                "        out[label] = 'ESCAPED'\n"
                "    except PermissionError:\n"
                "        out[label] = 'DENIED'\n"
                "try:\n"
                "    (secret.parent / 'pwn.txt').write_text('x', encoding='utf-8')\n"
                "    out['write_forbidden'] = 'ESCAPED'\n"
                "except PermissionError:\n"
                "    out['write_forbidden'] = 'DENIED'\n"
                "print(json.dumps(out))\n"
            )
            res = run_sandboxed_subprocess([str(py_exe), "-c", script], pol, timeout_s=5.0)
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr}")
            self.assertGreaterEqual(res.landlock_abi, 1)
            data = json.loads(res.stdout)
            self.assertEqual(data["read_back"], "allowed-ok")
            self.assertEqual(data["direct"], "DENIED")
            self.assertEqual(data["symlink"], "DENIED")
            self.assertEqual(data["dotdot"], "DENIED")
            self.assertEqual(data["write_forbidden"], "DENIED")

    def test_landlock_best_effort_false_fails_closed_when_abi_zero(self) -> None:
        from tools import sandbox_guard as sg

        with mock.patch.object(sg, "detect_landlock_abi", return_value=0):
            self.assertFalse(sg.enforce_landlock_self(["/usr"], [], best_effort=True))
            with self.assertRaises(CapabilityEnforcementError):
                sg.enforce_landlock_self(["/usr"], [], best_effort=False)

    def test_timeout_kills_sandboxed_worker_and_clears_registry(self) -> None:
        pol = CapPolicy(
            name="timeout_test",
            no_new_privs=True,
            rlimits=RlimitSpec(as_bytes=1024 * 1024 * 1024, cpu_seconds=5, nofile=64),
            landlock=LandlockSpec(enabled=False),
        )
        with tempfile.TemporaryDirectory() as td:
            shm_f = Path(td) / "hung.shm"
            shm_f.write_bytes(b"temp-shm")
            with WorkerRegistry(max_workers=4, max_per_owner=4) as reg:
                res = run_sandboxed_subprocess(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    pol,
                    timeout_s=0.15,
                    registry=reg,
                    slot_name="hung-worker",
                    shm_paths=[shm_f],
                )
                self.assertTrue(res.timed_out)
                self.assertLess(res.elapsed_s, 2.0)
                self.assertIsNone(reg.get("hung-worker"))
                self.assertFalse(shm_f.exists())

                # Conflict during registration must kill & reap spawned child with zero leak!
                p_live = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                try:
                    reg.register("occupied", p_live.pid, "owner-1")
                    before = {int(x) for x in os.listdir("/proc") if x.isdigit()} if sys.platform == "linux" else set()
                    with self.assertRaises(OwnershipConflictError):
                        run_sandboxed_subprocess(
                            [sys.executable, "-c", "import time; time.sleep(30)"],
                            pol,
                            timeout_s=1.0,
                            registry=reg,
                            slot_name="occupied",
                            owner_tag="owner-2",
                        )
                    if sys.platform == "linux":
                        leaked = []
                        for pid_s in os.listdir("/proc"):
                            if not pid_s.isdigit():
                                continue
                            pid_i = int(pid_s)
                            if pid_i in before:
                                continue
                            try:
                                st_txt = Path(f"/proc/{pid_i}/stat").read_text(encoding="utf-8")
                                ppid = int(st_txt[st_txt.rfind(")") + 2 :].split()[1])
                                if ppid == os.getpid():
                                    leaked.append(pid_i)
                            except OSError:
                                pass
                        self.assertEqual(leaked, [])
                finally:
                    p_live.kill()
                    p_live.wait(timeout=2.0)

    def test_bool_schema_missing_exe_stall_preservation_and_shm_counter(self) -> None:
        # Boolean schema_version=True (True == 1 in Python) must be rejected
        with self.assertRaises(PolicyValidationError):
            CapPolicy.from_dict({"schema_version": True, "name": "evil"})

        # Missing explicit executable path fails closed with CapabilityEnforcementError
        pol_pin = CapPolicy(
            name="missing_exe",
            pinned_executable_sha256="a" * 64,
            landlock=LandlockSpec(enabled=False),
        )
        with self.assertRaises(CapabilityEnforcementError):
            pol_pin.verify_executable("/nonexistent/voltasm/binary_does_not_exist")

        # Non-timeout error (succeeded=False) must NOT reset consecutive_stalls to 0
        pool = WorkerHealthPool(default_stall_threshold=2, default_cooldown_s=5.0)
        l1 = pool.acquire("w-stall")
        pool.release(l1, stalled=True, succeeded=False)
        self.assertEqual(pool.snapshot("w-stall").consecutive_stalls, 1)
        with self.assertRaises(ValueError):
            pool.execute("w-stall", lambda: (_ for _ in ()).throw(ValueError("bad")))
        self.assertEqual(pool.snapshot("w-stall").consecutive_stalls, 1)
        # Subsequent stall reaches threshold=2 and trips OPEN
        l2 = pool.acquire("w-stall")
        pool.release(l2, stalled=True, succeeded=False)
        self.assertEqual(pool.snapshot("w-stall").state, "OPEN")

        # Timed-out sandboxed worker SHM reclamation increments registry.reclaimed_shm_count
        pol_t = CapPolicy(
            name="shm_cnt_test",
            no_new_privs=True,
            rlimits=RlimitSpec(as_bytes=1024 * 1024 * 1024, cpu_seconds=5, nofile=64),
            landlock=LandlockSpec(enabled=False),
        )
        with tempfile.TemporaryDirectory() as td:
            shm_f = Path(td) / "timed_out.shm"
            shm_f.write_bytes(b"orphan")
            with WorkerRegistry(max_workers=4, max_per_owner=4) as reg:
                res = run_sandboxed_subprocess(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    pol_t,
                    timeout_s=0.1,
                    registry=reg,
                    slot_name="shm-counter-slot",
                    shm_paths=[shm_f],
                )
                self.assertTrue(res.timed_out)
                self.assertFalse(shm_f.exists())
                self.assertEqual(reg.reclaimed_shm_count, 1)


if __name__ == "__main__":
    unittest.main()
