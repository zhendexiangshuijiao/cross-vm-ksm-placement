#!/usr/bin/env python3
"""
Hardware-Agnostic Cross-VM KSM Directional Page Placement Benchmark Runner.

Supports two verification modes on any x86-64 Linux KVM + KSM host:
  1. `--mode scenarios`:
     Runs both `model_first` (model-vm loaded & warmed up first; peer-vm starts second)
     and `peer_first` (peer-vm locks frames in KSM stable tree first; model-vm starts second)
     across N tracked target/canary page pairs.
  2. `--mode repeated`:
     Runs R fully independent repeated trials on the single primary target page T0
     (fresh VMs and verified zero-stale KSM state before every trial).

Always restores original host KSM parameters and tears down VMs on exit.
"""
import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
import host_pfn_verify as hv


def load_env_file(path: str) -> dict:
    cfg = {}
    if not path or not os.path.isfile(path):
        return cfg
    with open(path, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
                v = v[1:-1]
            cfg[k] = v
    return cfg


def cfg_get(file_cfg: dict, key: str, default: str = "") -> str:
    env_val = os.environ.get(key)
    if env_val is not None and env_val != "":
        return env_val
    file_val = file_cfg.get(key)
    if file_val is not None and file_val != "":
        return file_val
    return default


class CrossVMRunner:
    def __init__(self, args, file_cfg: dict):
        self.args = args
        self.config_file = args.config or (
            os.path.join(REPO_ROOT, "config.env")
            if os.path.isfile(os.path.join(REPO_ROOT, "config.env"))
            else ""
        )
        self.work_dir = args.work_dir or cfg_get(
            file_cfg, "WORK_DIR", os.path.join(REPO_ROOT, "workdir")
        )
        self.runtime_dir = cfg_get(file_cfg, "RUNTIME_DIR", "/tmp/cross_vm_ksm")
        self.results_dir = args.results_dir or os.path.join(self.work_dir, "results")
        self.key_path = os.path.join(self.work_dir, "vm_key")
        self.pages_dir = os.path.join(self.work_dir, "public_pages_xor")

        self.model_port = int(cfg_get(file_cfg, "MODEL_SSH_PORT", "22231"))
        self.peer_port = int(cfg_get(file_cfg, "PEER_SSH_PORT", "22232"))
        self.guest_user = cfg_get(file_cfg, "GUEST_USER", "ubuntu")
        self.guest_swap_gb = int(cfg_get(file_cfg, "GUEST_SWAP_GB", "2"))

        self.py_mount_mode = cfg_get(file_cfg, "PY_MOUNT_MODE", "site_packages")
        self.py_host_path = cfg_get(file_cfg, "PY_HOST_PATH", "")
        self.guest_python_bin = cfg_get(file_cfg, "GUEST_PYTHON_BIN", "python3")

        self.tensor_key = cfg_get(
            file_cfg,
            "TARGET_TENSOR_KEY",
            "down_blocks.2.attentions.1.transformer_blocks.0.attn2.to_k.weight",
        )
        self.flat_idx = int(cfg_get(file_cfg, "TARGET_FLAT_IDX", "1068489"))
        self.expected_raw = cfg_get(file_cfg, "TARGET_EXPECTED_RAW", "")
        self.img_size = args.img_size or int(cfg_get(file_cfg, "IMG_SIZE", "128"))
        self.infer_steps = int(cfg_get(file_cfg, "INFER_STEPS", "4"))
        self.attention_slicing = cfg_get(file_cfg, "ENABLE_ATTENTION_SLICING", "1") != "0"

        self.ksm_pages_to_scan = int(cfg_get(file_cfg, "KSM_PAGES_TO_SCAN", "20000"))
        self.ksm_sleep_ms = int(cfg_get(file_cfg, "KSM_SLEEP_MS", "10"))
        self.ksm_smart_scan = int(cfg_get(file_cfg, "KSM_SMART_SCAN", "0"))
        self.delay_v_sec = (
            args.delay_v_sec
            if args.delay_v_sec is not None
            else float(cfg_get(file_cfg, "DELAY_V_SEC", "1.5"))
        )

        self.model_mon = os.path.join(self.runtime_dir, "vm_model.mon")
        self.peer_mon = os.path.join(self.runtime_dir, "vm_peer.mon")
        self.model_pid_file = os.path.join(self.runtime_dir, "vm_model.pid")
        self.peer_pid_file = os.path.join(self.runtime_dir, "vm_peer.pid")

        self.ssh_opts = [
            "-i",
            self.key_path,
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ConnectTimeout=5",
            "-o",
            "BatchMode=yes",
            "-o",
            "LogLevel=ERROR",
        ]

        # Propagate resolved env to helper shell scripts
        self.child_env = os.environ.copy()
        self.child_env["WORK_DIR"] = self.work_dir
        self.child_env["RUNTIME_DIR"] = self.runtime_dir
        if self.config_file:
            self.child_env["CONFIG_FILE"] = self.config_file

    def run_host_script(self, script_name: str, extra_args=None, check: bool = True):
        cmd = [os.path.join(SCRIPT_DIR, script_name)] + (extra_args or [])
        return subprocess.run(cmd, check=check, capture_output=True, text=True, env=self.child_env)

    def vm_ssh(self, port: int, cmd: str, check: bool = True, timeout: int = 120):
        target = "%s@127.0.0.1" % self.guest_user
        return subprocess.run(
            ["ssh", *self.ssh_opts, "-p", str(port), target, cmd],
            check=check,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def vm_scp_to(self, port: int, local_path: str, remote_path: str) -> None:
        target = "%s@127.0.0.1:%s" % (self.guest_user, remote_path)
        subprocess.run(
            ["scp", *self.ssh_opts, "-P", str(port), "-r", local_path, target],
            check=True,
            capture_output=True,
            text=True,
        )

    def vm_scp_from(self, port: int, remote_path: str, local_path: str) -> None:
        src = "%s@127.0.0.1:%s" % (self.guest_user, remote_path)
        subprocess.run(
            ["scp", *self.ssh_opts, "-P", str(port), src, local_path],
            check=True,
            capture_output=True,
            text=True,
        )

    def wait_for_ssh(self, port: int, label: str, timeout: int = 240) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            r = self.vm_ssh(port, "echo READY", check=False, timeout=8)
            if r.returncode == 0 and "READY" in r.stdout:
                print("[HOST] %s SSH ready in %.1fs" % (label, time.time() - t0), flush=True)
                return
            time.sleep(2)
        raise TimeoutError("%s SSH not ready within %ds" % (label, timeout))

    @staticmethod
    def read_ksm() -> dict:
        keys = [
            "run",
            "full_scans",
            "pages_shared",
            "pages_sharing",
            "pages_unshared",
            "pages_to_scan",
            "sleep_millisecs",
        ]
        if os.path.exists("/sys/kernel/mm/ksm/smart_scan"):
            keys.append("smart_scan")
        out = {}
        for k in keys:
            with open("/sys/kernel/mm/ksm/%s" % k, "r") as f:
                out[k] = int(f.read().strip())
        return out

    @staticmethod
    def set_ksm(**kwargs) -> None:
        for k, v in kwargs.items():
            path = "/sys/kernel/mm/ksm/%s" % k
            if v is not None and os.path.exists(path):
                with open(path, "w") as f:
                    f.write("%s\n" % v)

    def start_and_setup_model(self, num_extra_pages: int = 9):
        print("[HOST] Starting model-vm (private model block disk)...", flush=True)
        self.run_host_script("start_vm.sh", ["model"])
        with open(self.model_pid_file, "r") as f:
            mpid = int(f.read().strip())
        self.wait_for_ssh(self.model_port, "model-vm")
        self.vm_scp_to(
            self.model_port,
            os.path.join(SCRIPT_DIR, "model_vm_service.py"),
            "/tmp/model_vm_service.py",
        )

        setup_cmds = []
        if self.guest_swap_gb > 0:
            setup_cmds.append(
                "sudo fallocate -l %dG /swapfile && sudo chmod 600 /swapfile && "
                "sudo mkswap /swapfile >/dev/null && sudo swapon /swapfile && "
                "sudo sysctl -qw vm.swappiness=10" % self.guest_swap_gb
            )
        setup_cmds.append("sudo mkdir -p /mnt/model && sudo mount /dev/vdb /mnt/model")

        if self.py_mount_mode == "site_packages":
            setup_cmds.append(
                "sudo mkdir -p /opt/py_site && "
                "sudo mount -t 9p -o trans=virtio,version=9p2000.L,ro py_env /opt/py_site"
            )
            py_exec = "PYTHONPATH=/opt/py_site %s" % shlex.quote(self.guest_python_bin)
        elif self.py_mount_mode == "prefix":
            qpath = shlex.quote(self.py_host_path)
            setup_cmds.append(
                "sudo mkdir -p %s && "
                "sudo mount -t 9p -o trans=virtio,version=9p2000.L,ro py_env %s" % (qpath, qpath)
            )
            py_exec = shlex.quote(os.path.join(self.py_host_path, "bin", "python"))
        else:
            py_exec = shlex.quote(self.guest_python_bin)

        self.vm_ssh(self.model_port, " && ".join(setup_cmds))

        svc_args = [
            "/tmp/model_vm_service.py",
            "--model-dir",
            "/mnt/model",
            "--tensor-key",
            shlex.quote(self.tensor_key),
            "--flat-idx",
            str(self.flat_idx),
            "--state-file",
            "/tmp/model_state.json",
            "--num-extra-pages",
            str(num_extra_pages),
            "--img-size",
            str(self.img_size),
            "--infer-steps",
            str(self.infer_steps),
        ]
        if self.expected_raw:
            svc_args.extend(["--expected-raw", shlex.quote(self.expected_raw)])
        if not self.attention_slicing:
            svc_args.append("--no-attention-slicing")

        run_cmd = (
            "sudo systemd-run --unit=model-svc --collect "
            "/bin/bash -c '%s %s > /tmp/model_service.log 2>&1'"
            % (py_exec, " ".join(svc_args))
        )
        self.vm_ssh(self.model_port, run_cmd)

        t0 = time.time()
        while time.time() - t0 < 240:
            if "OK" in self.vm_ssh(
                self.model_port, "test -f /tmp/model_state.json && echo OK", check=False
            ).stdout:
                break
            time.sleep(2)
        else:
            log = self.vm_ssh(self.model_port, "cat /tmp/model_service.log", check=False).stdout
            raise TimeoutError("model_vm_service.py failed to initialize:\n%s" % log)

        local_state = os.path.join(self.results_dir, "model_state.json")
        self.vm_scp_from(self.model_port, "/tmp/model_state.json", local_state)
        with open(local_state, "r") as f:
            mstate = json.load(f)
        print(
            "[HOST] model-vm loaded model in %ss (PID=%d, target_gpa=%s)"
            % (mstate["load_sec"], mpid, mstate["pages"][0]["target_gpa"]),
            flush=True,
        )
        return mpid, mstate

    def trigger_model_inference(self, expected_count: int, tag: str) -> dict:
        self.vm_ssh(self.model_port, "touch /tmp/do_infer")
        t0 = time.time()
        while time.time() - t0 < 360:
            local = os.path.join(self.results_dir, "model_state_%s.json" % tag)
            self.vm_scp_from(self.model_port, "/tmp/model_state.json", local)
            with open(local, "r") as f:
                st = json.load(f)
            if st["inference_count"] >= expected_count:
                print(
                    "[HOST] Model inference #%d finished in %ss"
                    % (st["inference_count"], st["inference_secs"][-1]),
                    flush=True,
                )
                return st
            time.sleep(2)
        raise TimeoutError("Model inference #%d timed out" % expected_count)

    def start_and_setup_peer(
        self,
        num_trials: int,
        delay_v_sec: float,
        helper_layout: str,
        tag: str,
    ):
        print(
            "[HOST] Starting peer-vm (num_trials=%d, delay_v=%ss, layout=%s)..."
            % (num_trials, delay_v_sec, helper_layout),
            flush=True,
        )
        self.run_host_script("start_vm.sh", ["peer"])
        with open(self.peer_pid_file, "r") as f:
            ppid = int(f.read().strip())
        self.wait_for_ssh(self.peer_port, "peer-vm")
        self.vm_scp_to(
            self.peer_port,
            os.path.join(SCRIPT_DIR, "peer_vm_dedup.py"),
            "/tmp/peer_vm_dedup.py",
        )
        self.vm_scp_to(self.peer_port, self.pages_dir, "/tmp/public_pages")
        self.vm_ssh(
            self.peer_port,
            "sudo systemd-run --unit=peer-ksm --collect "
            "/bin/bash -c 'python3 /tmp/peer_vm_dedup.py "
            "--pages-dir /tmp/public_pages --num-trials %d --delay-v-sec %s "
            "--helper-layout %s --state-file /tmp/peer_state.json > /tmp/peer_dedup.log 2>&1'"
            % (num_trials, delay_v_sec, helper_layout),
        )

        t0 = time.time()
        while time.time() - t0 < 60:
            if "OK" in self.vm_ssh(
                self.peer_port, "test -f /tmp/peer_state.json && echo OK", check=False
            ).stdout:
                break
            time.sleep(1)
        else:
            log = self.vm_ssh(self.peer_port, "cat /tmp/peer_dedup.log", check=False).stdout
            raise TimeoutError("peer_vm_dedup.py failed:\n%s" % log)

        local_state = os.path.join(self.results_dir, "peer_state_%s.json" % tag)
        self.vm_scp_from(self.peer_port, "/tmp/peer_state.json", local_state)
        with open(local_state, "r") as f:
            pstate = json.load(f)
        print(
            "[HOST] peer-vm ready (PID=%d, %d selected frames V_0..V_%d)"
            % (ppid, num_trials, num_trials - 1),
            flush=True,
        )
        return ppid, pstate

    def snap_peer(self, ppid: int, pstate: dict):
        return hv.resolve_vm_gpas_batch(self.peer_mon, ppid, [t["gpa_v"] for t in pstate["trials"]])

    def snap_model(self, mpid: int, mstate: dict, limit: int):
        return hv.resolve_vm_gpas_batch(
            self.model_mon, mpid, [p["target_gpa"] for p in mstate["pages"][:limit]]
        )

    def snap_canaries(self, mpid: int, mstate: dict, ppid: int, pstate: dict, limit: int):
        mc = hv.resolve_vm_gpas_batch(
            self.model_mon, mpid, [p["canary_gpa"] for p in mstate["pages"][:limit]]
        )
        pc = hv.resolve_vm_gpas_batch(self.peer_mon, ppid, [t["gpa_c"] for t in pstate["trials"]])
        return mc, pc

    def run_scenario(self, scenario_name: str, num_trials: int, helper_layout: str) -> dict:
        print("\n==================== SCENARIO: %s ====================" % scenario_name, flush=True)
        self.run_host_script("stop_vms.sh", check=False)
        time.sleep(1.0)

        num_extra = max(0, num_trials - 1)
        if scenario_name == "model_first":
            mpid, mstate = self.start_and_setup_model(num_extra_pages=num_extra)
            mstate = self.trigger_model_inference(1, "%s_warmup" % scenario_name)

            ppid, pstate = self.start_and_setup_peer(
                num_trials=num_trials,
                delay_v_sec=self.delay_v_sec,
                helper_layout=helper_layout,
                tag=scenario_name,
            )
            mod_before = self.snap_model(mpid, mstate, num_trials)
            peer_before = self.snap_peer(ppid, pstate)
            if not all(mb["hpa"] != pb["hpa"] for mb, pb in zip(mod_before, peer_before)):
                raise AssertionError("Unexpected initial HPA collision before merge!")

            ksm_start = self.read_ksm()
            t_start = time.time()
            self.vm_ssh(self.peer_port, "touch /tmp/do_write")

            merge_times = [None] * num_trials
            canary_merged = [False] * num_trials
            while time.time() - t_start < 120:
                mod_now = self.snap_model(mpid, mstate, num_trials)
                peer_now = self.snap_peer(ppid, pstate)
                mc_now, pc_now = self.snap_canaries(mpid, mstate, ppid, pstate, num_trials)
                for i in range(num_trials):
                    if (
                        merge_times[i] is None
                        and mod_now[i]["hpa"] == peer_before[i]["hpa"]
                        and peer_now[i]["hpa"] == peer_before[i]["hpa"]
                        and mod_now[i]["is_ksm"]
                    ):
                        merge_times[i] = round(time.time() - t_start, 3)
                    if not canary_merged[i] and mc_now[i]["hpa"] == pc_now[i]["hpa"] and mc_now[i]["is_ksm"]:
                        canary_merged[i] = True
                if all(m is not None for m in merge_times) and all(canary_merged):
                    break
                time.sleep(0.5)

            ksm_after = self.read_ksm()
            mod_after = self.snap_model(mpid, mstate, num_trials)
            peer_after = self.snap_peer(ppid, pstate)
            peer_stable_mid = None
            pre_lock_sec = None

            mstate_post = self.trigger_model_inference(2, "%s_post" % scenario_name)
            mod_post = self.snap_model(mpid, mstate_post, num_trials)
            peer_post = self.snap_peer(ppid, pstate)
        else:
            ppid, pstate = self.start_and_setup_peer(
                num_trials=num_trials,
                delay_v_sec=self.delay_v_sec,
                helper_layout=helper_layout,
                tag=scenario_name,
            )
            peer_before = self.snap_peer(ppid, pstate)

            t_pre = time.time()
            self.vm_ssh(self.peer_port, "touch /tmp/do_write")
            while time.time() - t_pre < 60:
                peer_mid = self.snap_peer(ppid, pstate)
                peer_c_mid = hv.resolve_vm_gpas_batch(
                    self.peer_mon, ppid, [t["gpa_c"] for t in pstate["trials"]]
                )
                v_ok = all(
                    m["hpa"] == b["hpa"] and m["is_ksm"] and m["kpagecount"] >= 2
                    for m, b in zip(peer_mid, peer_before)
                )
                c_ok = all(m["is_ksm"] and m["kpagecount"] >= 2 for m in peer_c_mid)
                if v_ok and c_ok:
                    break
                time.sleep(0.3)
            pre_lock_sec = round(time.time() - t_pre, 3)
            peer_stable_mid = self.snap_peer(ppid, pstate)
            stable_ok = sum(
                1
                for m, b in zip(peer_stable_mid, peer_before)
                if m["hpa"] == b["hpa"] and m["is_ksm"] and m["kpagecount"] >= 2
            )
            print(
                "[HOST] Pre-model stable-tree lock: %d/%d frames locked in-place in %ss"
                % (stable_ok, num_trials, pre_lock_sec),
                flush=True,
            )

            ksm_start = self.read_ksm()
            mpid, mstate = self.start_and_setup_model(num_extra_pages=num_extra)
            t_start = time.time()
            mod_before = self.snap_model(mpid, mstate, num_trials)

            merge_times = [None] * num_trials
            canary_merged = [False] * num_trials
            while time.time() - t_start < 120:
                mod_now = self.snap_model(mpid, mstate, num_trials)
                peer_now = self.snap_peer(ppid, pstate)
                mc_now, pc_now = self.snap_canaries(mpid, mstate, ppid, pstate, num_trials)
                for i in range(num_trials):
                    if (
                        merge_times[i] is None
                        and mod_now[i]["hpa"] == peer_before[i]["hpa"]
                        and peer_now[i]["hpa"] == peer_before[i]["hpa"]
                        and mod_now[i]["is_ksm"]
                    ):
                        merge_times[i] = round(time.time() - t_start, 3)
                    if not canary_merged[i] and mc_now[i]["hpa"] == pc_now[i]["hpa"] and mc_now[i]["is_ksm"]:
                        canary_merged[i] = True
                if all(m is not None for m in merge_times) and all(canary_merged):
                    break
                time.sleep(0.5)

            ksm_after = self.read_ksm()
            mod_after = self.snap_model(mpid, mstate, num_trials)
            peer_after = self.snap_peer(ppid, pstate)

            mstate_post = self.trigger_model_inference(1, "%s_post" % scenario_name)
            mod_post = self.snap_model(mpid, mstate_post, num_trials)
            peer_post = self.snap_peer(ppid, pstate)

        # Unprivileged Canary CoW self-verification
        self.vm_ssh(self.peer_port, "touch /tmp/do_cow")
        pstate_post = None
        t_c0 = time.time()
        post_local = os.path.join(self.results_dir, "peer_state_post_%s.json" % scenario_name)
        while time.time() - t_c0 < 30:
            self.vm_scp_from(self.peer_port, "/tmp/peer_state.json", post_local)
            with open(post_local, "r") as f:
                pstate_post = json.load(f)
            if pstate_post["cow_done"]:
                break
            time.sleep(0.3)
        if not pstate_post or not pstate_post["cow_done"]:
            raise TimeoutError("Canary CoW probe timed out")

        rows = []
        for i in range(num_trials):
            strict_ok = (
                mod_after[i]["hpa"] == peer_before[i]["hpa"]
                and peer_after[i]["hpa"] == peer_before[i]["hpa"]
                and mod_after[i]["is_ksm"]
                and mod_after[i]["kpagecount"] >= 3
            )
            post_exact_ok = mod_post[i]["hpa"] == peer_before[i]["hpa"] and mod_post[i]["is_ksm"]
            post_shared_ok = mod_post[i]["hpa"] == peer_post[i]["hpa"] and mod_post[i]["is_ksm"]
            rows.append(
                {
                    "trial": i,
                    "is_primary_target_page": (i == 0),
                    "hpa_model_before": mod_before[i]["hpa"],
                    "hpa_peer_before": peer_before[i]["hpa"],
                    "peer_init_thp": peer_before[i]["is_thp"],
                    "hpa_peer_stable_mid": peer_stable_mid[i]["hpa"] if peer_stable_mid else None,
                    "hpa_model_after": mod_after[i]["hpa"],
                    "hpa_peer_after": peer_after[i]["hpa"],
                    "gpa_model_before_infer": mstate["pages"][i]["target_gpa"],
                    "gpa_model_post_infer": mstate_post["pages"][i]["target_gpa"],
                    "guest_gpa_unchanged_post_infer": (
                        mstate["pages"][i]["target_gpa"] == mstate_post["pages"][i]["target_gpa"]
                    ),
                    "hpa_model_post_infer": mod_post[i]["hpa"],
                    "hpa_peer_post_infer": peer_post[i]["hpa"],
                    "kpagecount_after": mod_after[i]["kpagecount"],
                    "kpagecount_post_infer": mod_post[i]["kpagecount"],
                    "is_ksm_after": mod_after[i]["is_ksm"],
                    "is_ksm_post_infer": mod_post[i]["is_ksm"],
                    "strict_direction_success": strict_ok,
                    "post_infer_exact_hpa_preserved": post_exact_ok,
                    "post_infer_ksm_shared_preserved": post_shared_ok,
                    "merge_time_sec": merge_times[i],
                    "cow_probe": pstate_post["cow_results"][i],
                }
            )

        n_ok = sum(1 for r in rows if r["strict_direction_success"])
        n_exact = sum(1 for r in rows if r["post_infer_exact_hpa_preserved"])
        n_shared = sum(1 for r in rows if r["post_infer_ksm_shared_preserved"])
        valid_times = [r["merge_time_sec"] for r in rows if r["merge_time_sec"] is not None]
        priv_ns = [r["cow_probe"]["private_write_ns"] for r in rows]
        cow1_ns = [r["cow_probe"]["canary_first_write_ns"] for r in rows]
        cow2_ns = [r["cow_probe"]["canary_second_write_ns"] for r in rows]

        summary = {
            "scenario": scenario_name,
            "num_trials": num_trials,
            "strict_placement_success": "%d/%d" % (n_ok, num_trials),
            "post_infer_exact_hpa_preserved": "%d/%d" % (n_exact, num_trials),
            "post_infer_ksm_shared_preserved": "%d/%d" % (n_shared, num_trials),
            "pre_model_lock_sec": pre_lock_sec,
            "model_load_sec": mstate["load_sec"],
            "model_infer_secs": mstate_post["inference_secs"],
            "merge_time_mean_sec": round(statistics.mean(valid_times), 3) if valid_times else None,
            "merge_time_std_sec": round(statistics.stdev(valid_times), 3) if len(valid_times) > 1 else 0.0,
            "ksm_full_scans_delta": ksm_after["full_scans"] - ksm_start["full_scans"],
            "cow_private_median_ns": statistics.median(priv_ns),
            "cow_canary_first_median_ns": statistics.median(cow1_ns),
            "cow_canary_second_median_ns": statistics.median(cow2_ns),
            "cow_ratio_vs_second_write": round(
                statistics.median(cow1_ns) / max(1, statistics.median(cow2_ns)), 2
            ),
            "model_target_meta": {
                "tensor_key": mstate["tensor_key"],
                "flat_idx": mstate["flat_idx"],
                "weight_raw_hex": mstate["weight_raw_hex"],
                "in_page_byte_offset": mstate["in_page_byte_offset"],
                "vma": mstate["vma"],
            },
            "trials": rows,
        }
        print(
            "[SUMMARY %s] StrictPlacement=%s, PostInferExactHPA=%s, PostInferShared=%s, "
            "MergeTime=%s+/-%ss, CoW=%sns vs 2ndWrite=%sns (%sx)"
            % (
                scenario_name,
                summary["strict_placement_success"],
                summary["post_infer_exact_hpa_preserved"],
                summary["post_infer_ksm_shared_preserved"],
                summary["merge_time_mean_sec"],
                summary["merge_time_std_sec"],
                summary["cow_canary_first_median_ns"],
                summary["cow_canary_second_median_ns"],
                summary["cow_ratio_vs_second_write"],
            ),
            flush=True,
        )
        return summary

    def run_single_independent_trial(self, trial_idx: int, total: int, helper_layout: str) -> dict:
        print(
            "\n========== INDEPENDENT TRIAL %d/%d (Primary Target Page T0) =========="
            % (trial_idx, total),
            flush=True,
        )
        self.run_host_script("stop_vms.sh", check=False)
        time.sleep(1.0)
        ksm_clean = self.read_ksm()
        if ksm_clean["pages_shared"] != 0 or ksm_clean["pages_sharing"] != 0:
            raise RuntimeError("Non-zero stale KSM state before trial: %s" % ksm_clean)

        mpid, mstate = self.start_and_setup_model(num_extra_pages=0)
        mstate = self.trigger_model_inference(1, "rep_trial%d_warm" % trial_idx)
        t0_meta = mstate["pages"][0]

        ppid, pstate = self.start_and_setup_peer(
            num_trials=1,
            delay_v_sec=self.delay_v_sec,
            helper_layout=helper_layout,
            tag="rep_trial%d" % trial_idx,
        )
        t0_peer = pstate["trials"][0]

        mb = hv.resolve_vm_gpas_batch(
            self.model_mon, mpid, [t0_meta["target_gpa"], t0_meta["canary_gpa"]]
        )
        pb = hv.resolve_vm_gpas_batch(
            self.peer_mon, ppid, [t0_peer["gpa_v"], t0_peer["gpa_c"]]
        )
        mod_before, peer_before = mb[0], pb[0]
        if mod_before["hpa"] == peer_before["hpa"]:
            raise AssertionError("Initial HPA unexpectedly equal before merge!")

        ksm_start = self.read_ksm()
        t_write = time.time()
        self.vm_ssh(self.peer_port, "touch /tmp/do_write")

        t0_merge_sec = None
        c0_merge_sec = None
        while time.time() - t_write < 120:
            mn = hv.resolve_vm_gpas_batch(
                self.model_mon, mpid, [t0_meta["target_gpa"], t0_meta["canary_gpa"]]
            )
            pn = hv.resolve_vm_gpas_batch(
                self.peer_mon, ppid, [t0_peer["gpa_v"], t0_peer["gpa_c"]]
            )
            if t0_merge_sec is None and mn[0]["hpa"] == pn[0]["hpa"] and mn[0]["is_ksm"]:
                t0_merge_sec = round(time.time() - t_write, 3)
            if c0_merge_sec is None and mn[1]["hpa"] == pn[1]["hpa"] and mn[1]["is_ksm"]:
                c0_merge_sec = round(time.time() - t_write, 3)
            if t0_merge_sec is not None and c0_merge_sec is not None:
                break
            time.sleep(0.25)

        ksm_after = self.read_ksm()
        mn = hv.resolve_vm_gpas_batch(
            self.model_mon, mpid, [t0_meta["target_gpa"], t0_meta["canary_gpa"]]
        )
        pn = hv.resolve_vm_gpas_batch(
            self.peer_mon, ppid, [t0_peer["gpa_v"], t0_peer["gpa_c"]]
        )
        mod_after, peer_after = mn[0], pn[0]

        mstate_post = self.trigger_model_inference(2, "rep_trial%d_post" % trial_idx)
        t0_post_gpa = mstate_post["pages"][0]["target_gpa"]
        mp = hv.resolve_vm_gpas_batch(self.model_mon, mpid, [t0_post_gpa])[0]
        pp = hv.resolve_vm_gpas_batch(self.peer_mon, ppid, [t0_peer["gpa_v"]])[0]

        self.vm_ssh(self.peer_port, "touch /tmp/do_cow")
        pstate_post = None
        t_c0 = time.time()
        post_local = os.path.join(self.results_dir, "peer_rep_post_%d.json" % trial_idx)
        while time.time() - t_c0 < 30:
            self.vm_scp_from(self.peer_port, "/tmp/peer_state.json", post_local)
            with open(post_local, "r") as f:
                pstate_post = json.load(f)
            if pstate_post["cow_done"]:
                break
            time.sleep(0.2)
        if not pstate_post or not pstate_post["cow_done"]:
            raise TimeoutError("Canary CoW probe timed out")

        strict_ok = (
            mod_after["hpa"] == peer_before["hpa"]
            and peer_after["hpa"] == peer_before["hpa"]
            and mod_after["is_ksm"]
            and mod_after["kpagecount"] >= 3
        )
        post_exact_ok = mp["hpa"] == peer_before["hpa"] and mp["is_ksm"] and mp["kpagecount"] >= 3
        post_shared_ok = mp["hpa"] == pp["hpa"] and mp["is_ksm"]
        cow = pstate_post["cow_results"][0]

        row = {
            "trial": trial_idx,
            "model_load_sec": mstate["load_sec"],
            "model_warmup_infer_sec": mstate["inference_secs"][0],
            "model_post_infer_sec": mstate_post["inference_secs"][1],
            "gpa_model_t0": t0_meta["target_gpa"],
            "gpa_model_post_infer": t0_post_gpa,
            "gpa_peer_v": t0_peer["gpa_v"],
            "gpa_gap_v_d_bytes": t0_peer["gpa_gap_v_d_bytes"],
            "hpa_model_before": mod_before["hpa"],
            "hpa_peer_before": peer_before["hpa"],
            "hpa_model_after": mod_after["hpa"],
            "hpa_peer_after": peer_after["hpa"],
            "hpa_model_post_infer": mp["hpa"],
            "hpa_peer_post_infer": pp["hpa"],
            "kpagecount_after": mod_after["kpagecount"],
            "kpagecount_post_infer": mp["kpagecount"],
            "is_ksm_after": mod_after["is_ksm"],
            "is_ksm_post_infer": mp["is_ksm"],
            "strict_direction_success": strict_ok,
            "post_infer_exact_hpa_preserved": post_exact_ok,
            "post_infer_ksm_shared_preserved": post_shared_ok,
            "merge_time_sec": t0_merge_sec,
            "canary_merge_time_sec": c0_merge_sec,
            "ksm_full_scans_delta": ksm_after["full_scans"] - ksm_start["full_scans"],
            "cow_probe": cow,
        }
        print(
            "[TRIAL %d/%d] strict=%s, post_exact=%s, HPA: %s -> %s (peer_before=%s), "
            "merge=%ss, CoW=%sns vs 2nd=%sns"
            % (
                trial_idx,
                total,
                strict_ok,
                post_exact_ok,
                mod_before["hpa"],
                mod_after["hpa"],
                peer_before["hpa"],
                t0_merge_sec,
                cow["canary_first_write_ns"],
                cow["canary_second_write_ns"],
            ),
            flush=True,
        )
        return row


def summarize_repeated(trials: list, orig_ksm: dict, tuned_ksm: dict, tensor_key: str, flat_idx: int) -> dict:
    n = len(trials)
    n_strict = sum(1 for r in trials if r["strict_direction_success"])
    n_exact = sum(1 for r in trials if r["post_infer_exact_hpa_preserved"])
    n_shared = sum(1 for r in trials if r["post_infer_ksm_shared_preserved"])
    m_times = [r["merge_time_sec"] for r in trials if r["merge_time_sec"] is not None]
    scans = [r["ksm_full_scans_delta"] for r in trials if r["strict_direction_success"]]
    cow1 = [r["cow_probe"]["canary_first_write_ns"] for r in trials]
    cow2 = [r["cow_probe"]["canary_second_write_ns"] for r in trials]
    priv = [r["cow_probe"]["private_write_ns"] for r in trials]
    return {
        "experiment": "independent_cross_vm_trials_primary_target_T0",
        "target": {"tensor_key": tensor_key, "flat_idx": flat_idx},
        "host_orig_ksm": orig_ksm,
        "host_tuned_ksm": tuned_ksm,
        "completed_trials": n,
        "strict_placement_success": "%d/%d" % (n_strict, n),
        "strict_placement_rate_pct": round(100.0 * n_strict / max(1, n), 2),
        "post_infer_exact_hpa_preserved": "%d/%d" % (n_exact, n),
        "post_infer_ksm_shared_preserved": "%d/%d" % (n_shared, n),
        "merge_time_mean_sec": round(statistics.mean(m_times), 3) if m_times else None,
        "merge_time_std_sec": round(statistics.stdev(m_times), 3) if len(m_times) > 1 else 0.0,
        "full_scans_mean": round(statistics.mean(scans), 2) if scans else None,
        "cow_canary_first_median_ns": statistics.median(cow1) if cow1 else None,
        "cow_canary_second_median_ns": statistics.median(cow2) if cow2 else None,
        "cow_private_median_ns": statistics.median(priv) if priv else None,
        "cow_median_ratio_vs_2nd_write": (
            round(statistics.median(cow1) / max(1, statistics.median(cow2)), 2) if cow1 else None
        ),
        "trials": trials,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Hardware-agnostic Cross-VM KSM page placement benchmark.")
    ap.add_argument("--config", default="", help="Path to config.env (defaults to <repo_root>/config.env).")
    ap.add_argument("--work-dir", default="", help="Override WORK_DIR.")
    ap.add_argument("--results-dir", default="", help="Override output results directory.")
    ap.add_argument(
        "--mode",
        choices=["scenarios", "repeated"],
        default="scenarios",
        help="'scenarios' runs model_first & peer_first; 'repeated' runs N independent T0 trials.",
    )
    ap.add_argument(
        "--scenario",
        choices=["both", "model_first", "peer_first"],
        default="both",
        help="Used when --mode=scenarios.",
    )
    ap.add_argument("--num-trials", type=int, default=0, help="Number of pages (scenarios) or repeats (repeated).")
    ap.add_argument("--helper-layout", choices=["low_end", "adjacent"], default="low_end")
    ap.add_argument("--delay-v-sec", type=float, default=None)
    ap.add_argument("--img-size", type=int, default=0)
    args = ap.parse_args()

    if os.geteuid() != 0:
        sys.exit("ERROR: Run with sudo (needed for Host KSM sysfs and /proc/kpage* verification).")

    cfg_path = args.config or os.path.join(REPO_ROOT, "config.env")
    file_cfg = load_env_file(cfg_path)
    runner = CrossVMRunner(args, file_cfg)
    num_trials = args.num_trials or int(cfg_get(file_cfg, "NUM_TRIALS", "10"))

    if not os.path.isfile(runner.key_path):
        sys.exit("ERROR: Guest SSH key not found: %s (run scripts/setup_env.sh first)" % runner.key_path)
    if not os.path.isdir(runner.pages_dir):
        sys.exit("ERROR: XOR templates dir not found: %s (run scripts/setup_env.sh first)" % runner.pages_dir)

    os.makedirs(runner.results_dir, exist_ok=True)
    orig_ksm = runner.read_ksm()
    tuned_ksm = {
        "run": 1,
        "pages_to_scan": runner.ksm_pages_to_scan,
        "sleep_millisecs": runner.ksm_sleep_ms,
    }
    if "smart_scan" in orig_ksm:
        tuned_ksm["smart_scan"] = runner.ksm_smart_scan

    print("[HOST] Original KSM config: %s" % orig_ksm, flush=True)
    try:
        runner.set_ksm(**tuned_ksm)
        print("[HOST] Tuned KSM config: %s" % runner.read_ksm(), flush=True)

        if args.mode == "scenarios":
            report = {"host_orig_ksm": orig_ksm, "host_tuned_ksm": tuned_ksm}
            if args.scenario in ("both", "model_first"):
                report["scenario_1_model_first"] = runner.run_scenario(
                    "model_first", num_trials=num_trials, helper_layout=args.helper_layout
                )
            if args.scenario in ("both", "peer_first"):
                report["scenario_2_peer_first"] = runner.run_scenario(
                    "peer_first", num_trials=num_trials, helper_layout=args.helper_layout
                )
            out_path = os.path.join(runner.results_dir, "cross_vm_ksm_scenarios_report.json")
            with open(out_path, "w") as f:
                json.dump(report, f, indent=2)
            os.chmod(out_path, 0o644)
            print("\n[DONE] Scenarios report saved to %s" % out_path, flush=True)
        else:
            trials = []
            out_path = os.path.join(runner.results_dir, "cross_vm_ksm_repeated_t0_report.json")
            for idx in range(1, num_trials + 1):
                row = runner.run_single_independent_trial(
                    trial_idx=idx, total=num_trials, helper_layout=args.helper_layout
                )
                trials.append(row)
                rep = summarize_repeated(
                    trials, orig_ksm, tuned_ksm, runner.tensor_key, runner.flat_idx
                )
                with open(out_path, "w") as f:
                    json.dump(rep, f, indent=2)
                os.chmod(out_path, 0o644)
            print("\n[DONE] Repeated T0 report saved to %s" % out_path, flush=True)
    finally:
        print("[HOST] Stopping VMs and restoring original KSM settings...", flush=True)
        runner.run_host_script("stop_vms.sh", check=False)
        runner.set_ksm(
            run=orig_ksm["run"],
            pages_to_scan=orig_ksm["pages_to_scan"],
            sleep_millisecs=orig_ksm["sleep_millisecs"],
            smart_scan=orig_ksm.get("smart_scan"),
        )
        print("[HOST] Restored KSM config: %s" % runner.read_ksm(), flush=True)


if __name__ == "__main__":
    main()
