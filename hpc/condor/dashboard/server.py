#!/usr/bin/env python3
"""Dashboard for the random golden chain and RTFIM sweeps on an HTCondor pool.

Runs on the laptop and talks to the condor access point over one persistent ssh connection:

    python3 hpc/condor/dashboard/server.py      # asks for the ssh password once, opens the browser

The connection settings (host, port, login, repo folder on the access point) are read from
hpc/condor/condor.local.env (gitignored; asked for and written on the first start; template:
hpc/condor/condor.local.env.example). Command-line flags override them.

Models (MODELS below), ground states by the hybrid ITE (explicit warm-up, then implicit steps), swept over the length L and
a coupling:
  RGC    the random golden chain with couplings J ∈ {1, a} (probability 1/2 each): hpc/RandomGoldenChain_HybridITE.jl
  RTFIM  the critical random transverse-field Ising chain, h, J ∈ {1, e^(-2W)}: hpc/RTFIM_HybridITE.jl, without symmetry or
         with Z2-symmetric tensors, on CPUs or on a GPU. GPU jobs run at most GPU_TIME_LIMIT seconds; *Submit* continues the
         unfinished ones from their stored state. *Compare* puts several sweeps side by side (entropy, time, memory).
A sweep is a tag (the fixed settings); its grid has L as x axis and the coupling as y axis. The page colours the grid by job
state or by an observable.

Workflow: every condor job runs the ITE and the observables of one point. *Gather*
copies finished results to this repo's data/ folder and then deletes them (and their logs) on the access point, so
nothing piles up there. The laptop is the archive: the grid shows the laptop's and the access point's results together,
*Submit* decides which points still need a run from both, *Recompute observables* uploads only the needed states and
runs observables-only jobs (a changed observables script is detected through its git hash), and *Plot* runs the
entanglement-scaling script locally on the laptop's data.

Options: --host, --port, --user, --remote-dir (override condor.local.env), --julia (Julia command on the access point,
default juliaup with the Manifest's version), --local-julia (Julia on the laptop, default "julia"), --http-port (8765),
--no-browser, --gather-dest (the laptop's data root, default this repo), --local DIR (testing: no ssh, DIR plays the
access point), --selftest. Python 3 standard library only.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CONFIG = os.path.join(REPO, "hpc", "condor", "condor.local.env")
JOB_ATTRS = ("ClusterId,ProcId,JobStatus,BHC_model,BHC_stage,BHC_tag,BHC_x,BHC_y,BHC_points,RemoteHost,LastRemoteHost,"
             "HoldReason,EnteredCurrentStatus,QDate,CompletionDate,ExitCode,RemoveReason,"
             "RemoteUserCpu,RemoteSysCpu,JobCurrentStartDate,RequestCpus,RequestMemory,ResidentSetSize,ResidentSetSize_RAW,"
             "RemoteWallClockTime,NumJobStarts")
STALL_AFTER = 30 * 60   # s: a running job that used less than STALL_CPU cores on average after this long is flagged
STALL_CPU = 0.05
GPU_TIME_LIMIT = 4 * 3600   # s: longest time limit of a GPU job (with its setup), and the default
GATHER_MIN_AGE = 2  # minutes: younger result files may still be written by condor

RE_TAG = re.compile(r"^[A-Za-z0-9._+-]+$")
RE_POINT = re.compile(r"^-?\d+(\.\d{4})?$")   # a point value as in the file names: L an integer, a %.4f
NUM = r"^[0-9.eE+-]+$"
# Environment variables the actions may pass to the condor scripts, with the allowed values
PARAMS = {
    "TAU_WARM": NUM, "DTAU_WARM": NUM, "D_WARM": r"^\d+$", "DTAU": NUM, "MAXD": r"^\d+$", "FILTER_CAP": NUM,
    "MAXITER": r"^\d+$", "CONVTOL": NUM, "PPN": r"^\d+$", "OBS_THREADS": r"^\d+$",
    "MEM": r"^\d+(\.\d+)? ?[KMGT]?B?$", "DISK": r"^\d+(\.\d+)? ?[KMGT]?B?$",
    "REQUIREMENTS": r"^[A-Za-z0-9_ .<>=!&|()\"']*$", "NICE": r"^(TRUE|FALSE)$",
    "N_SAMPLES": r"^\d+$", "LMIN": r"^\d+$",
    "POINTS": r"^[0-9.\- ,]*$", "SEED": r"^\d+$", "DRYRUN": r"^[01]$",
    "SYMMETRY": r"^(none|Z2)$", "DEVICE": r"^(cpu|gpu)$", "TIME_LIMIT": r"^\d+$",
    "GPU_REQUIREMENTS": r"^[A-Za-z0-9_ .<>=!&|()\"']*$", "RESUME": r"^[01]$", "CHUNK": r"^[1-9]\d*$",
}


def settings_tag(values):
    """The part of a tag that names the settings of the hybrid ITE, values verbatim, with "_fc<FILTER_CAP>" appended when a
    filter cap is set."""
    cap = values.get("FILTER_CAP", "")
    return (f"tw{values['TAU_WARM']}_dtw{values['DTAU_WARM']}_Dw{values['D_WARM']}_dt{values['DTAU']}"
            f"_D{values['MAXD']}" + (f"_fc{cap}" if cap else ""))


def rgc_tag(values):
    """Tag of an RGC sweep, e.g. L-a_tw5.0_dtw0.05_Dw8_dt1.0_D16. The page builds the same string (tagOf)."""
    return "L-a_" + settings_tag(values)


def rtfim_tag(values):
    """Tag of an RTFIM sweep: symmetry and device first, e.g. L-W_Z2_gpu_tw5.0_dtw0.05_Dw8_dt1.0_D32_fc1.0."""
    return f"L-W_{values['SYMMETRY']}_{values['DEVICE']}_" + settings_tag(values)


# The models the dashboard drives. A sweep is (model, tag); its points are (x, y), the values of its two axes as in
# the file names: data/<dir>/<tag>/<X><x>/<Y><y>.jld2 (and _obs.csv), X and Y the axis names; x = L is an integer, y %.4f.
# The tag is built here ("tag") and in the page from the fixed settings, and passed to the scripts as TAG
_RES = ["PPN", "MEM", "REQUIREMENTS", "NICE", "POINTS"]
MODELS = {
    "RGC": {
        "dir": "RandomGoldenChain_HybridITE",
        "obs_script": "hpc/observables_RandomGoldenChain_HybridITE.jl",
        "plot_script": "hpc/plot_RandomGoldenChain_HybridITE.jl",     # S̄(L/2) and its local slope against L
        "scripts": {"submit": "hpc/condor/sweep_RGC.sh", "recompute_obs": "hpc/condor/obs_RGC.sh"},
        "tag": rgc_tag,
        "axes": ("L", "a"),
        "attrs": ("BHC_x", "BHC_y"),                    # job attributes with the point values
        "select": ' && BHC_model =?= "RGC"',            # extra ClassAd constraint for its jobs
        "prefix": {"ite": "RGC", "obs": "RGC_obs"},     # log file prefixes (JOBNAME of the scripts)
        "grid": ("LS", "AS"),                           # the page's value lists of the two axes
        "obs_marker": "L = {x}, a = {y}",               # point marker in the observables log
        "model_params": ["TAU_WARM", "DTAU_WARM", "D_WARM", "DTAU", "MAXD", "FILTER_CAP"],
        "optional": ["FILTER_CAP"],                     # model parameters that may be empty (FILTER_CAP: no cap)
        "extra": {"submit": ["SEED"]},
        "plot_params": ["LMIN"],
    },
    "RTFIM": {
        "dir": "RTFIM_HybridITE",
        "obs_script": "hpc/observables_RTFIM_HybridITE.jl",
        "plot_script": None,                            # its sweeps are plotted by the compare action
        "compare_script": "hpc/plot_RTFIM_compare.jl",
        "scripts": {"submit": "hpc/condor/sweep_RTFIM.sh", "recompute_obs": "hpc/condor/obs_RTFIM.sh"},
        "tag": rtfim_tag,
        "axes": ("L", "W"),
        "attrs": ("BHC_x", "BHC_y"),
        "select": ' && BHC_model =?= "RTFIM"',
        "prefix": {"ite": "RTFIM", "obs": "RTFIM_obs"},
        "grid": ("LS", "WS"),
        "obs_marker": "L = {x}, W = {y}",
        "model_params": ["SYMMETRY", "DEVICE", "TAU_WARM", "DTAU_WARM", "D_WARM", "DTAU", "MAXD", "FILTER_CAP"],
        "optional": ["FILTER_CAP"],
        "extra": {"submit": ["SEED", "TIME_LIMIT", "GPU_REQUIREMENTS"]},
        "plot_params": ["LMIN"],
    },
}
COMPARE_PLOTS = ("entropy", "diagnostics")              # the figures of compare_script
COMMON = {"submit": ["MAXITER", "CONVTOL", "N_SAMPLES", "OBS_THREADS", "DISK", "DRYRUN", "RESUME"] + _RES,
          "recompute_obs": ["N_SAMPLES", "CHUNK"] + _RES, "plot": []}


def model_of(name):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}")
    return MODELS[name]


def script_params(model, action):
    m = MODELS[model]
    return m["model_params"] + m["extra"].get(action, []) + COMMON[action] + (m["plot_params"] if action == "plot" else [])


def out_of_time(stopped):
    """Whether a run stopped at its time limit (or was killed in a step), so that Submit simply continues it."""
    return bool(stopped) and stopped.startswith(("time limit", "interrupted"))


def axes_of(model, tag=None):
    """Names of the two axes of a sweep."""
    return MODELS[model]["axes"]


def point_value(v, axis):
    """A grid value as in the file names: L an integer, the other axis %.4f."""
    return str(int(round(float(v)))) if axis == 0 else f"{float(v):.4f}"


def point_file(model, tag, x, y, suffix=".jld2"):
    """Relative path of a point's state (suffix .jld2) or observables (_obs.csv) file."""
    X, Y = axes_of(model)
    return f"data/{MODELS[model]['dir']}/{tag}/{X}{x}/{Y}{y}{suffix}"


# ---- configuration (kept out of the repo)

def read_config():
    cfg = {}
    if os.path.isfile(CONFIG):
        with open(CONFIG) as f:
            for line in f:
                m = re.match(r"^\s*([A-Z_]+)\s*=\s*(.*?)\s*$", line)
                if m and not line.lstrip().startswith("#"):
                    cfg[m.group(1)] = m.group(2)
    return cfg


def resolve_connection(args):
    cfg = read_config()
    keys = [("host", "CONDOR_HOST", "Access point host name"), ("port", "CONDOR_PORT", "ssh port"),
            ("user", "CONDOR_USER", "Your login on the access point"),
            ("remote_dir", "CONDOR_REMOTE_DIR", "Repo folder on the access point, relative to your home")]
    changed = False
    for attr, key, prompt in keys:
        if getattr(args, attr) is None:
            value = cfg.get(key, "")
            if not value or value.startswith("<"):
                default = "DisorderKit.jl" if key == "CONDOR_REMOTE_DIR" else ""
                value = input(f"{prompt}{f' [{default}]' if default else ''}: ").strip() or default
                cfg[key] = value
                changed = True
            setattr(args, attr, value)
    if changed:
        with open(CONFIG, "w") as f:
            f.write("# Connection to the condor access point for hpc/condor/dashboard/server.py (gitignored, do not commit)\n")
            for _, key, _ in keys:
                f.write(f"{key}={cfg[key]}\n")
        print(f"Saved the connection settings in {CONFIG} (gitignored).")
    args.port = str(args.port)


class Remote:
    """Runs shell commands in the repo on the access point (over the ssh master connection) or locally (--local)."""

    def __init__(self, args):
        self.local = args.local
        self.host, self.port, self.user, self.dir = args.host, args.port, args.user, args.remote_dir
        self.target = f"{self.user}@{self.host}" if not self.local else ""
        self.sock = os.path.expanduser(f"~/.ssh/condor-dashboard-{self.user}@{self.host}-{self.port}.sock")
        self.julia = args.julia
        self.lost = False

    def _argv(self, cmd):
        """argv plus the script to feed on stdin. The script goes over stdin, not as an argument, because a long one
        (e.g. the rm of the logs of many gathered points) exceeds the kernel's argument length limit. It is wrapped in
        { ...; } </dev/null so bash reads it completely before running it and the commands in it do not eat it."""
        script = f"{{ cd {shlex.quote(self.local or self.dir)} && {cmd}\n}} </dev/null\n"
        if self.local:
            return ["bash", "-s"], script
        return ["ssh", "-S", self.sock, "-o", "BatchMode=yes", "-p", self.port, self.target, "bash -s"], script

    def connect(self):
        if self.local:
            return True
        check = ["ssh", "-S", self.sock, "-O", "check", "-p", self.port, self.target]
        if subprocess.run(check, capture_output=True).returncode == 0:
            return True
        print(f"Connecting to {self.target} (one password prompt; the connection is kept open for 12 h) ...")
        rc = subprocess.run(["ssh", "-M", "-S", self.sock, "-o", "ControlPersist=12h", "-o", "ServerAliveInterval=60",
                             "-p", self.port, "-fN", self.target]).returncode
        self.lost = rc != 0
        return rc == 0

    def run(self, cmd, timeout=300):
        try:
            argv, script = self._argv(cmd)
            p = subprocess.run(argv, input=script, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, "", f"timed out after {timeout} s"
        if p.returncode == 255 and not self.local:
            self.lost = subprocess.run(["ssh", "-S", self.sock, "-O", "check", "-p", self.port, self.target],
                                       capture_output=True).returncode != 0
        return p.returncode, p.stdout, p.stderr

    def stream(self, cmd, emit):
        argv, script = self._argv(cmd)
        return stream(argv, emit, input=script)

    def path(self, rel=""):
        """rsync address of a path relative to the repo on the access point."""
        if self.local:
            return os.path.join(self.local, rel)
        return f"{self.target}:{self.dir}/{rel}"

    def rsync_ssh(self):
        return [] if self.local else ["-e", f"ssh -S {self.sock} -o BatchMode=yes -p {self.port}"]


def stream(argv, emit, input=None, **kw):
    p = subprocess.Popen(argv, stdin=subprocess.PIPE if input is not None else None, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1, **kw)
    if input is not None:
        p.stdin.write(input)
        p.stdin.close()
    for line in p.stdout:
        emit(line.rstrip("\n"))
    return p.wait()


# ---- state of the points

QUEUE_STATE = {1: "idle", 2: "running", 4: "running", 5: "held", 6: "running", 7: "idle"}


def job_info(j, now=None):
    info = {"id": f"{j.get('ClusterId')}.{j.get('ProcId')}", "status": j.get("JobStatus"),
            "host": j.get("RemoteHost") or j.get("LastRemoteHost"), "since": j.get("EnteredCurrentStatus"),
            "hold_reason": j.get("HoldReason"), "exit_code": j.get("ExitCode"), "remove_reason": j.get("RemoveReason")}
    start = j.get("JobCurrentStartDate")
    if j.get("JobStatus") == 2 and start:
        # CPU use of the current run: average number of busy cores (condor updates RemoteUserCpu every few minutes)
        wall = max((now or time.time()) - start, 1)
        cpu = (j.get("RemoteUserCpu") or 0) + (j.get("RemoteSysCpu") or 0)
        info.update(start=start, wall=wall, cpus=j.get("RequestCpus"), cores_used=cpu / wall,
                    stalled=wall > STALL_AFTER and cpu / wall < STALL_CPU)
    if j.get("JobStatus") == 4:
        # finished job: total wall time over all its runs (RemoteWallClockTime), else that of the last run
        rt = j.get("RemoteWallClockTime")
        if not isinstance(rt, (int, float)) and j.get("CompletionDate") and start:
            rt = j["CompletionDate"] - start
        info.update(runtime=rt if isinstance(rt, (int, float)) else None, starts=j.get("NumJobStarts"))
    req = j.get("RequestMemory")
    if isinstance(req, (int, float)) and req > 0:
        # ResidentSetSize: peak of the job (KB, rounded up by condor), ResidentSetSize_RAW: current (KB). condor's
        # MemoryUsage is the expression (ResidentSetSize + 1023) / 1024, which condor_q -json does not evaluate
        peak = j.get("ResidentSetSize")
        info.update(mem_req=req, mem_peak=(peak + 1023) // 1024 if isinstance(peak, (int, float)) else None)
        if info["mem_peak"] is not None:
            info["mem_frac"] = info["mem_peak"] / req
        rss = j.get("ResidentSetSize_RAW")
        if j.get("JobStatus") == 2 and isinstance(rss, (int, float)):
            info["mem_now"] = rss / 1024
    return info


# ---- progress of running jobs, from their live stdout/stderr (condor_tail)

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
RE_MARK = re.compile(r"^== (\d\d:\d\d:\d\d) (?:setup: (.*)|julia (\S+).*)$")    # run_julia.sh's phase markers
RE_INFO = re.compile(r"^\[ Info: (?:(\d\d:\d\d:\d\d) )?(.*?)\s*$")               # ITE log lines (time stamp optional)
RE_ITER = re.compile(r"^Iteration (\d+), cap = (\d+)")
RE_DE = re.compile(r"^Convergence error: \(E, dE\) = \(([^,]+), ([^)]+)\)")
ITE_STEPS = ("Partition function", "Normalization filter", "Compress", "Linear solve", "Convergence error", "Finalize")
RE_STAGE = re.compile(r"^(Warm-up|Implicit):")   # stage markers of the hybrid ITE job (warm-up, then implicit steps)


def parse_progress(out, err):
    """Phase of a job from its stdout (run_julia.sh markers) and its ITE step from its stderr (log lines).
    Jobs started before the markers existed: "Julia x (juliaup)" without a later julia marker means Pkg.instantiate."""
    out, err = ANSI.sub("", out or ""), ANSI.sub("", err or "")
    res = {"phase": "starting", "phase_since": None, "script": None, "stage": None, "iteration": None, "cap": None,
           "step": None, "step_since": None, "E": None, "dE": None, "error": None}
    for line in out.splitlines():
        m = RE_MARK.match(line)
        if m:
            res["phase_since"] = m[1]
            if m[2] is not None:
                res["phase"], res["script"] = "setup: " + m[2], None
            else:
                res["script"] = m[3]
                res["phase"] = "observables" if "observables" in m[3] else "ITE"
        elif line.startswith("Julia ") and "(juliaup)" in line:
            res["phase"], res["phase_since"] = "setup: Pkg.instantiate", None
        elif res["phase"] == "starting" and "juliaup" in line.lower():
            res["phase"] = "setup: julia install"
    for line in err.splitlines():
        if line.startswith("ERROR:"):
            res["error"] = line
        m = RE_INFO.match(line)
        if not m:
            continue
        stamp, msg = m[1], m[2]
        st = RE_STAGE.match(msg)
        if st:
            res.update(stage=st[1], iteration=None, cap=None, step=None, step_since=stamp)
            continue
        it = RE_ITER.match(msg)
        if it:
            res.update(iteration=int(it[1]), cap=int(it[2]), step="Iteration start", step_since=stamp)
            continue
        name = next((x for x in ITE_STEPS if msg.startswith(x)), None)
        if name is None:
            continue
        res["step"], res["step_since"] = name, stamp
        de = RE_DE.match(msg)
        if de:
            try:
                res["E"], res["dE"] = float(de[1]), float(de[2])
            except ValueError:
                pass
    if res["phase"] != "ITE" and res["phase"] != "observables":
        res.update(stage=None, iteration=None, cap=None, step=None, step_since=None)
    tail = [x for x in err.splitlines() if x.strip()][-12:]
    res["tail"] = "\n".join(tail)
    return res


def merge(remote, local, queue, history, obs_version="", attrs=("BHC_x", "BHC_y")):
    """One record per point (x, y) from the access point's files (remote), the laptop's files (local), the queue and
    the history (jobs matched through the point attributes attrs). A state on the access point is newer than the
    laptop's copy (it is gathered later)."""
    points = {}

    def entry(key):
        return points.setdefault(key, {"x": key[0], "y": key[1], "remote": None, "local": None})

    for where, st in (("remote", remote), ("local", local)):
        for p in st.get("points", []):
            entry((p["x"], p["y"]))[where] = p
    for x, y in remote.get("planned", []):
        entry((x, y))
    active = {"ite": {}, "obs": {}}
    for j in queue:
        stage = j.get("BHC_stage")
        if stage not in active or j.get("JobStatus") == 3:
            continue
        for key in job_points(j, attrs):
            entry(key)
            old = active[stage].get(key)
            if old is None or (j.get("ClusterId", 0), j.get("ProcId", 0)) > (old.get("ClusterId", 0), old.get("ProcId", 0)):
                active[stage][key] = j
    last = {"ite": {}, "obs": {}}
    for j in history:
        stage = j.get("BHC_stage")
        if stage not in last:
            continue
        rank = (j.get("CompletionDate") or j.get("EnteredCurrentStatus") or 0, j.get("ClusterId", 0))
        for key in job_points(j, attrs):
            entry(key)
            if key not in last[stage] or rank > last[stage][key][0]:
                last[stage][key] = (rank, j)

    def failure(j):
        if j.get("JobStatus") == 3:
            return "removed" + (f": {j['RemoveReason']}" if j.get("RemoveReason") else "")
        if j.get("ExitCode") not in (None, 0):
            return f"exit code {j['ExitCode']}"
        return "finished without its output files"

    out = []
    for key, p in points.items():
        r, l = p["remote"] or {}, p["local"] or {}
        f = r if r.get("state") else l            # the state that counts: the access point's (newer) or the laptop's
        o = r if r.get("obs") else l               # observables: likewise
        where = [w for w, x in (("laptop", l), ("access point", r)) if x.get("state") or x.get("obs")]
        rec = {"x": p["x"], "y": p["y"], "eps": f.get("eps"), "nsteps": f.get("nsteps"), "maxiter": f.get("maxiter"), "resumed_from": f.get("resumed_from"), "seed": f.get("seed"),
               "convtol": f.get("convtol"), "mtime": f.get("mtime"), "has_state": bool(f.get("state")), "stopped": f.get("stopped"),
               "obs_version": o.get("obs_version"), "where": where,
               "on_remote": bool(r.get("state") or r.get("obs")), "reason": None, "job": None, "obs_job": None,
               "values": o.get("values") or {}, "labels": o.get("labels") or {}, "out_of_time": False}
        j = active["ite"].get(key)
        if j is not None:
            rec["state"], rec["job"] = QUEUE_STATE.get(j.get("JobStatus"), "idle"), job_info(j)
            if rec["state"] == "held":
                rec["reason"] = j.get("HoldReason")
        elif f.get("state"):
            if f.get("error"):
                rec["state"], rec["reason"] = "failed", "unreadable state: " + f["error"]
            else:
                rec["state"] = "done" if f.get("converged") else "unconverged"
                if out_of_time(f.get("stopped")):
                    rec["reason"], rec["out_of_time"] = f["stopped"] + "; Submit continues it", True
                elif f.get("stopped"):   # an implicit step failed: the run stored its last completed state
                    rec["reason"] = "stopped early at implicit " + " · ".join(l.strip() for l in f["stopped"].splitlines() if l.strip())
                if key in last["ite"] and last["ite"][key][1].get("JobStatus") == 4:
                    rec["job"] = job_info(last["ite"][key][1])   # the finished job: runtime, peak RAM
        elif key in last["ite"]:
            j = last["ite"][key][1]
            rec["state"], rec["reason"], rec["job"] = "failed", failure(j), job_info(j)
        else:
            rec["state"] = "none"
        oj = active["obs"].get(key)
        if oj is not None:
            rec["obs"], rec["obs_job"] = QUEUE_STATE.get(oj.get("JobStatus"), "idle"), job_info(oj)
        elif o.get("obs"):
            stale = bool(obs_version) and o.get("obs_version") != obs_version
            rec["obs"] = "outdated" if stale else "done"
            if key in last["obs"] and last["obs"][key][1].get("JobStatus") == 4:
                rec["obs_job"] = job_info(last["obs"][key][1])
        elif key in last["obs"] and f.get("state"):
            rec["obs"], rec["obs_job"] = "failed", job_info(last["obs"][key][1])
        else:
            rec["obs"] = "none"
        out.append(rec)
    out.sort(key=lambda r: (float(r["x"]), float(r["y"])))
    return out


def job_points(j, attrs=("BHC_x", "BHC_y")):
    """The points (x, y) of a job: BHC_points "x1_y1,x2_y2,..." (observables jobs of several points), else the point
    attributes attrs."""
    pts = j.get("BHC_points")
    if isinstance(pts, str) and pts:
        return [tuple(x.split("_", 1)) for x in pts.split(",") if "_" in x]
    key = (j.get(attrs[0]), j.get(attrs[1]))
    return [] if None in key else [key]


def point_constraint(x, y, attrs=("BHC_x", "BHC_y")):
    """ClassAd constraint matching the jobs of the point (x, y), single-point or with BHC_points."""
    a, b = attrs
    return f'(({a} =?= "{x}" && {b} =?= "{y}") || stringListMember("{x}_{y}", BHC_points) =?= true)'


def parse_progress_dump(text):
    """Output of Dashboard.progress's remote loop: @@JOB <id> <stage> <x> <y>, @@OUT <stdout>, @@ERR <stderr>."""
    jobs, cur, part = [], None, None
    for line in text.splitlines():
        if line.startswith("@@JOB ") or line == "@@END":
            if cur:
                jobs.append(cur)
            cur, part = None, None
            if line != "@@END":
                parts = line.split()
                cur = {"id": parts[1], "stage": parts[2] if len(parts) > 2 else None,
                       "x": parts[3] if len(parts) > 3 else None, "y": parts[4] if len(parts) > 4 else None,
                       "out": [], "err": []}
        elif cur is not None and line in ("@@OUT", "@@ERR"):
            part = cur["out"] if line == "@@OUT" else cur["err"]
        elif part is not None:
            part.append(line)
    if cur:
        jobs.append(cur)
    res = []
    for j in jobs:
        out, err = "\n".join(j.pop("out")), "\n".join(j.pop("err"))
        res.append({**j, **parse_progress(out, err)})
    return res


def needs_run(p, maxiter, convtol, force=False):
    """Same rule as the ITE scripts' --status, on the merged record of a point."""
    if p.get("state") in ("idle", "running", "held"):
        return None                                   # in the queue
    if force or not p.get("has_state"):
        return "run"
    eps = p.get("eps")
    eps = float("inf") if eps is None else eps
    if eps <= convtol:
        return None
    if maxiter > (p.get("maxiter") or 0) or (p.get("stopped") and (p.get("nsteps") or 0) < maxiter):
        return "resume"                               # continues the ITE from the stored state (also a run that stopped early)
    if convtol < (p.get("convtol") or float("inf")):
        return "rerun"
    return None


def parse_json_section(text, default):
    text = text.strip()
    if not text:
        return default
    for line in reversed(text.splitlines()):  # sweep_status.jl prints one line; ignore warnings before it
        line = line.strip()
        if line.startswith("{") or line.startswith("["):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                break
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default


def sections(out):
    parts, name = {}, None
    for line in out.splitlines():
        if line.startswith("@@"):
            name = line[2:].strip()
            parts[name] = []
        elif name:
            parts[name].append(line)
    return {k: "\n".join(v) for k, v in parts.items()}


class Dashboard:
    def __init__(self, args):
        self.args = args
        self.remote = Remote(args)
        self.lock = threading.Lock()
        self.cache = {}
        self.local_cache = {}
        self.tasks = {}
        self.current = None
        self.local_julia = shlex.split(args.local_julia)

    # ---- queries

    @staticmethod
    def check_sweep(model, tag):
        model_of(model)
        if not RE_TAG.match(tag):
            raise ValueError("bad tag")

    def condor_constraint(self, model, tag):
        return f'BHC_tag =?= "{tag}"' + MODELS[model]["select"]

    def obs_version(self, model):
        p = subprocess.run(["git", "-C", REPO, "hash-object", MODELS[model]["obs_script"]], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else ""

    def local_scan(self, model, tag):
        """sweep_status.jl on the laptop's data (cached until the folder changes)."""
        folder = os.path.join(self.args.gather_dest, "data", MODELS[model]["dir"], tag)
        sig = [0, 0.0]
        for root, _, files in os.walk(folder):
            for name in files:
                sig[0] += 1
                sig[1] = max(sig[1], os.path.getmtime(os.path.join(root, name)))
        sig = tuple(sig)
        hit = self.local_cache.get((model, tag))
        if hit and hit[0] == sig:
            return hit[1]
        if sig[0] == 0:
            res = {"points": [], "planned": []}
        else:
            p = subprocess.run([*self.local_julia, f"--project={REPO}", "--startup-file=no",
                                os.path.join(REPO, "hpc", "condor", "sweep_status.jl"), model, tag],
                               cwd=self.args.gather_dest, capture_output=True, text=True, timeout=600)
            res = parse_json_section(p.stdout, None)
            if res is None:
                raise RuntimeError("reading the laptop's data failed: " + (p.stderr.strip().splitlines() or ["?"])[-1])
        self.local_cache[(model, tag)] = (sig, res)
        return res

    def status(self, model, tag, fresh=False):
        self.check_sweep(model, tag)
        m = MODELS[model]
        key = (model, tag)
        with self.lock:
            hit = self.cache.get(key)
            if hit and not fresh and time.time() - hit[0] < 10:
                return hit[1]
        c = shlex.quote(self.condor_constraint(model, tag))
        cmd = (f"echo @@STATUS; {self.remote.julia} --project=. --startup-file=no hpc/condor/sweep_status.jl {model} {tag} 2>/dev/null; "
               f"echo @@QUEUE; command -v condor_q >/dev/null && condor_q \"$USER\" -constraint {c} -json -attributes {JOB_ATTRS} 2>/dev/null; "
               f"echo @@HISTORY; command -v condor_history >/dev/null && condor_history \"$USER\" -constraint {c} -json -attributes {JOB_ATTRS} -limit 3000 2>/dev/null; "
               f"echo @@END")
        rc, out, err = self.remote.run(cmd, timeout=180)
        if rc == 255 and not self.args.local:
            raise ConnectionError(err.strip() or "ssh connection lost")
        s = sections(out)
        remote = parse_json_section(s.get("STATUS", ""), {"points": [], "planned": []})
        queue = parse_json_section(s.get("QUEUE", ""), [])
        history = parse_json_section(s.get("HISTORY", ""), [])
        local = self.local_scan(model, tag)
        points = merge(remote, local, queue, history, self.obs_version(model), m["attrs"])
        counts, obs_counts = {}, {}
        for p in points:
            counts[p["state"]] = counts.get(p["state"], 0) + 1
            obs_counts[p["obs"]] = obs_counts.get(p["obs"], 0) + 1
        f = self.plot_file(model, tag)
        res = {"model": model, "tag": tag, "axes": list(axes_of(model)), "points": points, "counts": counts,
               "obs_counts": obs_counts,
               "clusters": sorted({j.get("ClusterId") for j in queue if j.get("ClusterId") is not None}),
               "queue_size": len(queue), "time": time.time(),
               "to_gather": sum(1 for p in points if p["on_remote"] and p["state"] not in ("idle", "running", "held")
                                and p["obs"] not in ("idle", "running", "held")),
               "on_laptop": sum(1 for p in points if "laptop" in p["where"]),
               "stalled": sum(1 for p in points if p["state"] == "running" and (p["job"] or {}).get("stalled")),
               "out_of_time": sum(1 for p in points if p["out_of_time"] and p["state"] == "unconverged"),
               "plot_mtime": os.path.getmtime(f) if os.path.isfile(f) else None}
        with self.lock:
            self.cache[key] = (time.time(), res)
        return res

    def sweeps(self):
        """Every sweep of every model: on the access point, on the laptop or in the queue."""
        cmd = (f"echo @@LIST; {self.remote.julia} --project=. --startup-file=no hpc/condor/sweep_status.jl --list 2>/dev/null; "
               "echo @@QUEUE; command -v condor_q >/dev/null && condor_q \"$USER\" -constraint 'BHC_tag =!= undefined' "
               "-af BHC_model BHC_tag 2>/dev/null; echo @@END")
        rc, out, err = self.remote.run(cmd, timeout=120)
        if rc == 255 and not self.args.local:
            raise ConnectionError(err.strip() or "ssh connection lost")
        s = sections(out)
        found = {}
        for x in parse_json_section(s.get("LIST", ""), []):
            found[(x["model"], x["tag"])] = {**x, "n_states": 0, "on_remote": x["n_states"]}
        # the laptop's sweeps (the archive)
        for name, m in MODELS.items():
            X, Y = axes_of(name)
            root = os.path.join(self.args.gather_dest, "data", m["dir"])
            for tag in sorted(os.listdir(root)) if os.path.isdir(root) else []:
                folder = os.path.join(root, tag)
                if not (os.path.isdir(folder) and RE_TAG.match(tag)):
                    continue
                states = [f for _, _, fs in os.walk(folder) for f in fs if re.match(rf"^{Y}-?[\d.]+\.jld2$", f)]
                x = found.setdefault((name, tag), {"model": name, "tag": tag, "on_remote": 0, "n_obs": 0})
                x["n_states"] = len(states)
                x["mtime"] = max(x.get("mtime", 0), os.path.getmtime(folder))
        queued = {}
        for parts in (line.split() for line in s.get("QUEUE", "").splitlines()):
            if len(parts) == 2 and parts[0] in MODELS:
                k = (parts[0], parts[1])
                queued[k] = queued.get(k, 0) + 1
                found.setdefault(k, {"model": parts[0], "tag": parts[1], "n_states": 0, "on_remote": 0, "n_obs": 0,
                                     "mtime": time.time()})
        for k, x in found.items():
            x["queued"] = queued.get(k, 0)
            x.setdefault("n_states", 0)
            x["axes"] = list(axes_of(k[0]))
        return sorted(found.values(), key=lambda x: -x.get("mtime", 0))

    def log(self, model, tag, x, y, stage):
        self.check_sweep(model, tag)
        if not (RE_POINT.match(x) and RE_POINT.match(y)):
            raise ValueError("bad point")
        m = MODELS[model]
        X, Y = axes_of(model)
        d = f"logs/{m['dir']}/{tag}/condor" + ("/obs" if stage == "obs" else "")
        prefix = m["prefix"]["obs" if stage == "obs" else "ite"]
        marker = m["obs_marker"].format(X=X, Y=Y, x=x, y=y)
        # A running job's files on the access point stay empty until it ends: show its live output instead
        pc = (f'{self.condor_constraint(model, tag)} && BHC_stage =?= "{"obs" if stage == "obs" else "ite"}" && '
              f'{point_constraint(x, y, m["attrs"])}')
        c = shlex.quote(pc + " && JobStatus == 2")
        cmd = (f"id=$(condor_q \"$USER\" -constraint {c} -format '%d.' ClusterId -format '%d\\n' ProcId 2>/dev/null | head -1); "
               f"if [ -n \"$id\" ]; then echo \"== job $id is running: live stdout (condor_tail)\"; "
               f"timeout 30 condor_tail -maxbytes 8000 $id 2>&1 | tail -n 60; echo; echo \"== live stderr\"; "
               f"timeout 30 condor_tail -stderr -maxbytes 12000 $id 2>&1 | tail -n 60; exit 0; fi; "
               # observables jobs of several points: the log of the newest finished job of this point (by job id)
               + (f"id=$(condor_history \"$USER\" -constraint {shlex.quote(pc)} -limit 1 -format '%d.' ClusterId "
                  f"-format '%d\\n' ProcId 2>/dev/null | head -1); "
                  f"f=; [ -n \"$id\" ] && f=$(ls {d}/{prefix}_$id.err 2>/dev/null); "
                  # its setup and the section of this point (from its \"== … point k of n: <marker>\" line)
                  f"if [ -n \"$f\" ]; then o=\"${{f%.err}}.out\"; echo \"== $o (job $id, setup and this point)\"; "
                  f"awk -v m={shlex.quote(marker)} '/^== .* point [0-9]+ of [0-9]+: / {{ s = index($0, m) > 0; p = 1 }} !p || s' "
                  f"\"$o\" | tail -n 80; echo; echo \"== $f\"; tail -n 60 \"$f\"; exit 0; fi; " if stage == "obs" else "") +
               f"f=$(ls -t {d}/{prefix}_{X}{x}_{Y}{y}_*.err 2>/dev/null | head -1); "
               f"if [ -z \"$f\" ]; then echo 'No log files for this point on the access point (gathered points have no logs left).'; exit 0; fi; "
               f"o=\"${{f%.err}}.out\"; echo \"== $o\"; tail -n 60 \"$o\" 2>/dev/null; echo; echo \"== $f\"; tail -n 60 \"$f\"")
        rc, out, err = self.remote.run(cmd, timeout=60)
        return out + err

    def progress(self, model, tag, x=None, y=None):
        """Phase and ITE step of the running jobs of a sweep (or of one point), from their live output."""
        self.check_sweep(model, tag)
        if x is not None and not (RE_POINT.match(x) and RE_POINT.match(y)):
            raise ValueError("bad point")
        m = MODELS[model]
        c = self.condor_constraint(model, tag) + " && JobStatus == 2"
        if x is not None:
            c += " && " + point_constraint(x, y, m["attrs"])
        a, b = m["attrs"]
        cmd = (f"condor_q \"$USER\" -constraint {shlex.quote(c)} -af ClusterId ProcId BHC_stage {a} {b} 2>/dev/null | "
               "while read c p st x y; do echo \"@@JOB $c.$p $st $x $y\"; echo @@OUT; "
               "timeout 30 condor_tail -maxbytes 20000 $c.$p 2>&1 < /dev/null; echo; echo @@ERR; "
               "timeout 30 condor_tail -stderr -maxbytes 20000 $c.$p 2>&1 < /dev/null; echo; done; echo @@END")
        rc, out, err = self.remote.run(cmd, timeout=300)
        if rc == 255 and not self.args.local:
            raise ConnectionError(err.strip() or "ssh connection lost")
        jobs = parse_progress_dump(out)
        if x is not None:
            for j in jobs:   # observables jobs of several points have no point attributes
                if j.get("x") in (None, "undefined"):
                    j["x"], j["y"] = x, y
        return {"time": time.time(), "jobs": jobs}

    def plot_file(self, model, tag):
        """The PNG of the plot script of a sweep."""
        return os.path.join(self.args.gather_dest, "plots", f"{MODELS[model]['dir']}_{tag}.png")

    def compare_file(self, model, kind):
        """A PNG of the compare script."""
        if kind not in COMPARE_PLOTS or not model_of(model).get("compare_script"):
            raise ValueError("no such plot")
        return os.path.join(self.args.gather_dest, "plots", f"{MODELS[model]['dir']}_compare_{kind}.png")

    def compare(self, model, tags):
        """The points of several sweeps of a model on the laptop, with their observables and cost, and the figures."""
        for tag in tags:
            self.check_sweep(model, tag)
        keys = ("x", "y", "converged", "stopped", "eps", "nsteps", "error", "values", "labels")
        files = {k: self.compare_file(model, k) for k in COMPARE_PLOTS}
        return {"model": model,
                "sweeps": [{"tag": tag, "points": [{k: p.get(k) for k in keys} for p in self.local_scan(model, tag)["points"]]}
                           for tag in tags],
                "plots": {k: os.path.getmtime(f) if os.path.isfile(f) else None for k, f in files.items()}}

    # ---- actions (one at a time, output streamed to the page)

    def start(self, action, params):
        with self.lock:
            if self.current and not self.tasks[self.current]["done"]:
                raise RuntimeError("another action is still running")
            tid = uuid.uuid4().hex[:8]
            task = {"id": tid, "action": action, "lines": [], "done": False, "rc": None, "needs_confirm": False,
                    "started": time.time()}
            self.tasks[tid] = task
            self.current = tid
        threading.Thread(target=self._run, args=(task, action, params), daemon=True).start()
        return task

    def _run(self, task, action, params):
        emit = task["lines"].append
        try:
            rc = self._action(task, action, params, emit)
        except Exception as e:  # noqa: BLE001 - shown in the page
            emit(f"ERROR: {e}")
            rc = 1
        task["rc"], task["done"] = rc, True
        with self.lock:
            self.cache.clear()

    @staticmethod
    def _check(params, keys):
        out = {}
        for k in keys:
            v = str(params.get(k, "")).strip()
            if v == "":
                continue
            if not re.match(PARAMS[k], v):
                raise ValueError(f"invalid value for {k}: {v!r}")
            out[k] = v
        return out

    def _env(self, values):
        env = [f"{k}={shlex.quote(v)}" for k, v in values.items()]
        env.append(f'JULIA="{self.remote.julia}"')  # double quotes: $HOME expands on the access point
        return " ".join(env)

    def _sync(self, params, emit, task):
        emit("$ git status (laptop)")
        dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.rstrip()
        ahead = subprocess.run(["git", "-C", REPO, "rev-list", "--count", "@{u}..HEAD"],
                               capture_output=True, text=True).stdout.strip()
        problems = []
        if dirty:
            problems.append("uncommitted changes on the laptop:\n" + dirty)
        if ahead not in ("", "0"):
            problems.append(f"{ahead} commit(s) on the laptop not pushed")
        if problems and params.get("confirm") != "1":
            for p in problems:
                emit("WARNING: " + p)
            emit("These changes will NOT be used on the cluster (it runs the code on GitHub).")
            emit("Commit and push them first, or press 'Continue anyway'.")
            task["needs_confirm"] = True
            return 2
        emit("Continuing with the code on GitHub (laptop changes ignored)." if problems
             else "laptop: everything committed and pushed")
        if self.args.local:
            emit("local mode: skipping git pull on the access point")
            return 0
        emit("$ git pull --ff-only (access point)")
        rc = self.remote.stream("git pull --ff-only 2>&1", emit)
        if rc != 0:
            emit("git pull failed: resolve it on the access point (ssh, cd to the repo, git status).")
            return rc
        emit("$ Pkg.instantiate() (access point)")
        return self.remote.stream(f"{self.remote.julia} --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate()' 2>&1", emit)

    @staticmethod
    def _grid(model, params):
        kx, ky = MODELS[model]["grid"]
        xs = [point_value(v, 0) for v in str(params.get(kx, "")).split()]
        ys = [point_value(v, 1) for v in str(params.get(ky, "")).split()]
        return [(x, y) for x in xs for y in ys]

    def _values(self, model, tag, params, action):
        """Checked environment of an action's script, with TAG, after checking that the parameters give the selected
        sweep's tag (the page and rgc_tag agree)."""
        values = self._check(params, script_params(model, action))
        for k in MODELS[model]["model_params"]:
            if k not in values and k not in MODELS[model].get("optional", []):
                raise ValueError(f"{k} is not set")
        want = MODELS[model]["tag"](values)
        if want != tag:
            raise ValueError(f"the parameters give the tag {want}, not the selected sweep {tag}")
        for k in MODELS[model].get("optional", []):
            values.setdefault(k, "")                  # passed as set but empty: unset would give the script's default
        if values.get("DEVICE") == "gpu" and action == "submit":
            limit = int(values.get("TIME_LIMIT", GPU_TIME_LIMIT))
            if not 1800 <= limit <= GPU_TIME_LIMIT:
                raise ValueError(f"the time limit of a GPU job must be between 0.5 and {GPU_TIME_LIMIT / 3600:g} h")
            values["TIME_LIMIT"] = str(limit)
        values["TAG"] = tag
        return values

    def _action(self, task, action, params, emit):
        if action == "compare":
            return self._compare(params, emit)
        model, tag = params.get("model", "RGC"), params.get("tag", "")
        if not (model in MODELS and RE_TAG.match(tag)):
            raise ValueError("no sweep selected")
        m = MODELS[model]
        script = m["scripts"].get("submit" if action in ("preview", "recompute_point") else action)
        if action in ("submit", "preview"):
            values = self._values(model, tag, params, "submit")
            maxiter, convtol = int(values.get("MAXITER", 30)), float(values.get("CONVTOL", 1e-7))
            st = self.status(model, tag, fresh=True)
            known = {(p["x"], p["y"]): p for p in st["points"]}
            grid = self._grid(model, params) or list(known)
            force = params.get("FORCE") == "1"
            todo, nrun, nrerun, nresume, nskip, nqueued = [], 0, 0, 0, 0, 0
            upload = []   # states of resumed points that are only on the laptop
            for key in grid:
                p = known.get(key, {"state": "none", "has_state": False})
                why = needs_run(p, maxiter, convtol, force)
                if why is None:
                    nqueued += p.get("state") in ("idle", "running", "held")
                    nskip += p.get("state") not in ("idle", "running", "held")
                    continue
                nrun += why == "run"
                nrerun += why == "rerun"
                nresume += why == "resume"
                if why == "resume" and not p.get("on_remote"):
                    upload.append(key)
                todo.append(key)
            emit(f"{len(todo)} point(s) to submit ({nrun} new, {nresume} resumed from their state up to MAXITER, "
                 f"{nrerun} rerun from scratch for the new CONVTOL), {nskip} done, {nqueued} in the queue")
            if not todo:
                return 0
            values["POINTS"] = ",".join(f"{x} {y}" for x, y in todo)
            values["RESUME"] = "0" if force else "1"
            if action == "preview":
                values["DRYRUN"] = "1"
                if upload:
                    emit(f"(submit would first upload {len(upload)} state(s) from the laptop to resume them)")
            else:
                if upload:
                    emit(f"Uploading {len(upload)} state(s) from the laptop to the access point, to resume them ...")
                    rel = [point_file(model, tag, x, y) for x, y in upload]
                    rc = self._rsync(rel, self.args.gather_dest + "/", self.remote.path(), emit)
                    if rc != 0:
                        return rc
                rc = self._sync(params, emit, task)
                if rc != 0:
                    return rc
            cmd = f"env {self._env(values)} bash {script} 2>&1"
            emit(f"$ bash {script}  ({len(todo)} points)")
            return self.remote.stream(cmd, emit)
        if action == "recompute_point":
            # One point from scratch (also a converged one), with the SEED the page drew, so the rerun does not
            # reproduce the stored state. The stored state is overwritten.
            values = self._values(model, tag, params, "submit")
            if "SEED" not in values:
                raise ValueError("SEED is not set")
            pt = str(params.get("POINT", "")).split()
            if len(pt) != 2:
                raise ValueError("no point selected")
            x, y = point_value(pt[0], 0), point_value(pt[1], 1)
            st = self.status(model, tag, fresh=True)
            p = next((q for q in st["points"] if (q["x"], q["y"]) == (x, y)), None)
            if p is not None and p.get("state") in ("idle", "running", "held"):
                raise ValueError(f"point {x} {y} still has a job in the queue ({p['state']}); remove it first")
            values.update(POINTS=f"{x} {y}", FORCE="1", RESUME="0")
            rc = self._sync(params, emit, task)
            if rc != 0:
                return rc
            emit(f"$ bash {script}  (point {x} {y} from scratch, SEED = {values['SEED']})")
            return self.remote.stream(f"env {self._env(values)} bash {script} 2>&1", emit)
        if action == "recompute_obs":
            values = self._values(model, tag, params, "recompute_obs")
            st = self.status(model, tag, fresh=True)
            todo = [p for p in st["points"] if p["has_state"] and p["obs"] in ("none", "outdated", "failed")
                    and p["state"] not in ("idle", "running", "held")]
            emit(f"{len(todo)} point(s) need observables (missing, outdated or failed)")
            if not todo:
                return 0
            upload = [p for p in todo if "laptop" in p["where"] and not p["on_remote"]]
            if upload:
                emit(f"Uploading {len(upload)} state(s) from the laptop to the access point ...")
                rel = [point_file(model, tag, p["x"], p["y"]) for p in upload]
                rc = self._rsync(rel, self.args.gather_dest + "/", self.remote.path(), emit)
                if rc != 0:
                    return rc
            rc = self._sync(params, emit, task)
            if rc != 0:
                return rc
            values["POINTS"] = ",".join(f"{p['x']} {p['y']}" for p in todo)
            emit(f"$ bash {script}  ({len(todo)} points)")
            return self.remote.stream(f"env {self._env(values)} bash {script} 2>&1", emit)
        if action in ("remove_held", "remove_all"):
            c = self.condor_constraint(model, tag) + (" && JobStatus == 5" if action == "remove_held" else "")
            cmd = f"condor_rm \"$USER\" -constraint {shlex.quote(c)} 2>&1"
            emit(f"$ condor_rm (jobs of this sweep{', held only' if action == 'remove_held' else ''})")
            return self.remote.stream(cmd, emit)
        if action == "gather":
            return self._gather(model, tag, emit)
        if action == "plot" and m["plot_script"]:
            values = self._values(model, tag, params, "plot")
            env = {**os.environ, **values, "DATA_DIR": "data"}
            cmd = [*self.local_julia, f"--project={os.path.join(REPO, 'examples')}", "--startup-file=no",
                   os.path.join(REPO, m["plot_script"]), tag]
            emit(f"$ julia {m['plot_script']} {tag}  (on the laptop, data in {self.args.gather_dest}/data)")
            return stream(cmd, emit, cwd=self.args.gather_dest, env=env)
        raise ValueError(f"unknown action {action}")

    def _compare(self, params, emit):
        """Run the compare script of a model on the laptop's data of the sweeps params["tags"] (the first: the reference)."""
        model, tags = params.get("model", ""), params.get("tags") or []
        script = model_of(model).get("compare_script")
        if not script:
            raise ValueError("this model has no comparison")
        if not tags:
            raise ValueError("tick at least one sweep")
        for tag in tags:
            self.check_sweep(model, tag)
        env = {**os.environ, **self._check(params, ["LMIN"]), "DATA_DIR": "data"}
        emit(f"$ julia {script} {' '.join(tags)}  (on the laptop, data in {self.args.gather_dest}/data)")
        return stream([*self.local_julia, f"--project={os.path.join(REPO, 'examples')}", "--startup-file=no",
                       os.path.join(REPO, script), *tags], emit, cwd=self.args.gather_dest, env=env)

    def _rsync(self, rel, src, dst, emit, remove_source=False):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("\n".join(rel) + "\n")
            listfile = f.name
        try:
            cmd = ["rsync", "-a", "--itemize-changes", f"--files-from={listfile}", *self.remote.rsync_ssh()]
            if remove_source:
                cmd.append("--remove-source-files")
            return stream([*cmd, src, dst], emit)
        finally:
            os.unlink(listfile)

    def _gather(self, model, tag, emit):
        """Copy the finished results of this sweep to the laptop, then delete them and their logs on the access point."""
        m = MODELS[model]
        X, Y = axes_of(model)
        data = f"data/{m['dir']}/{tag}"
        logs = f"logs/{m['dir']}/{tag}/condor"
        ite, obs = m["prefix"]["ite"], m["prefix"]["obs"]
        a, b = m["attrs"]
        c = shlex.quote(self.condor_constraint(model, tag))
        # Result files older than GATHER_MIN_AGE min of points without a job in the queue (any stage)
        cmd = (f"echo @@FILES; [ -d {data} ] && find {data} -type f \\( -name '{Y}*.jld2' -o -name '{Y}*_obs.csv' \\) "
               f"-mmin +{GATHER_MIN_AGE}; "
               f"echo @@ACTIVE; command -v condor_q >/dev/null && condor_q \"$USER\" -constraint {c} -af {a} {b} BHC_points 2>/dev/null; "
               f"echo @@END")
        rc, out, err = self.remote.run(cmd, timeout=120)
        if rc == 255 and not self.args.local:
            raise ConnectionError(err.strip() or "ssh connection lost")
        s = sections(out)
        active = set()
        for line in s.get("ACTIVE", "").splitlines():
            parts = line.split()
            if len(parts) == 3:
                job = {k: v for k, v in zip((a, b, "BHC_points"), parts) if v != "undefined"}
                active.update(job_points(job, m["attrs"]))
        files, points = [], set()
        for path in s.get("FILES", "").splitlines():
            mt = re.match(rf"^{re.escape(data)}/{X}(-?\d+(?:\.\d{{4}})?)/{Y}(-?\d+\.\d{{4}})(_obs\.csv|\.jld2)$", path.strip())
            if mt and (mt.group(1), mt.group(2)) not in active:
                files.append(path.strip())
                points.add((mt.group(1), mt.group(2)))
        if not files:
            emit("Nothing to gather: no finished results on the access point (results younger than "
                 f"{GATHER_MIN_AGE} min or of points still in the queue wait for the next Gather).")
            return 0
        emit(f"Copying {len(files)} file(s) of {len(points)} point(s) to the laptop; each file is deleted on the access "
             "point only after it was copied completely:")
        rc = self._rsync(files, self.remote.path(), self.args.gather_dest + "/", emit, remove_source=True)
        if rc != 0:
            emit(f"rsync failed (exit {rc}): nothing more is deleted. Press Gather again to retry.")
            return rc
        missing = [f for f in files if not os.path.isfile(os.path.join(self.args.gather_dest, f))]
        if missing:
            emit(f"ERROR: {len(missing)} file(s) not found on the laptop after the copy, e.g. {missing[0]}")
            return 1
        emit(f"Copied to {os.path.join(self.args.gather_dest, data)}")
        # Logs of the gathered points, and (if no job of this sweep is left) the cluster logs, points and submit files
        rm = [f"rm -f {logs}/{ite}_{X}{x}_{Y}{y}_*.out {logs}/{ite}_{X}{x}_{Y}{y}_*.err" for x, y in sorted(points)]
        if not active:
            rm.append(f"rm -f {logs}/*.log {logs}/points_*.txt {logs}/resume_*.txt {logs}/*.submit {logs}/obs/*.log "
                      f"{logs}/obs/points_*.txt {logs}/obs/*.submit {logs}/obs/{obs}_*.out {logs}/obs/{obs}_*.err")
        rm.append(f"for d in {data} logs/{m['dir']}/{tag}; do [ -d \"$d\" ] && find \"$d\" -type d -empty -delete; done; true")
        rc, _, err = self.remote.run("; ".join(rm), timeout=120)
        emit(f"Deleted the logs of {len(points)} gathered point(s) on the access point"
             + ("" if active else ", and the cluster logs and submit files (no job of this sweep left)")
             + ("" if rc == 0 else f" (with errors: {err.strip()})"))
        self.local_cache.pop((model, tag), None)
        return 0

    def info(self):
        rc, out, _ = self.remote.run(f"test -f Project.toml && echo repo; {self.remote.julia} --startup-file=no -e 'print(VERSION)' 2>/dev/null; echo; "
                                     "command -v condor_q >/dev/null && echo condor", timeout=60)
        lines = out.split()
        return {"host": "local test: " + self.args.local if self.args.local else self.remote.target,
                "connected": rc != 255 and not self.remote.lost,
                "repo": "repo" in lines, "condor": "condor" in lines,
                "julia": next((x for x in lines if re.match(r"^\d+\.\d+\.\d+", x)), None),
                "gather_dest": self.args.gather_dest}


def make_handler(dash):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    with open(os.path.join(HERE, "index.html"), "rb") as f:
                        return self._send(200, f.read(), "text/html; charset=utf-8")
                if u.path == "/api/info":
                    return self._send(200, dash.info())
                if u.path == "/api/sweeps":
                    return self._send(200, dash.sweeps())
                if u.path == "/api/status":
                    return self._send(200, dash.status(q.get("model", "RGC"), q["tag"], q.get("fresh") == "1"))
                if u.path == "/api/log":
                    return self._send(200, {"text": dash.log(q.get("model", "RGC"), q["tag"], q["x"], q["y"],
                                                             q.get("stage", "ite"))})
                if u.path == "/api/progress":
                    return self._send(200, dash.progress(q.get("model", "RGC"), q["tag"], q.get("x"), q.get("y")))
                if u.path == "/api/plot":
                    model = q.get("model", "RGC")
                    dash.check_sweep(model, q["tag"])
                    path = dash.plot_file(model, q["tag"])
                    if not os.path.isfile(path):
                        return self._send(404, {"error": "no plot yet"})
                    with open(path, "rb") as f:
                        return self._send(200, f.read(), "image/png")
                if u.path == "/api/compare":
                    return self._send(200, dash.compare(q.get("model", ""), [t for t in q.get("tags", "").split(",") if t]))
                if u.path == "/api/compare_plot":
                    path = dash.compare_file(q.get("model", ""), q.get("kind", ""))
                    if not os.path.isfile(path):
                        return self._send(404, {"error": "no plot yet"})
                    with open(path, "rb") as f:
                        return self._send(200, f.read(), "image/png")
                if u.path == "/api/task":
                    t = dash.tasks.get(q.get("id")) or (dash.tasks.get(dash.current) if dash.current else None)
                    if t is None:
                        return self._send(200, None)
                    since = int(q.get("since", 0))
                    return self._send(200, {**{k: v for k, v in t.items() if k != "lines"}, "lines": t["lines"][since:],
                                            "n": len(t["lines"])})
                return self._send(404, {"error": "not found"})
            except ConnectionError as e:
                return self._send(503, {"error": f"connection to the access point lost ({e}); restart the dashboard"})
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": str(e)})

        def do_POST(self):
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/action":
                    t = dash.start(body.get("action"), body.get("params", {}))
                    return self._send(200, {"id": t["id"]})
                return self._send(404, {"error": "not found"})
            except Exception as e:  # noqa: BLE001
                return self._send(400, {"error": str(e)})

    return Handler


def selftest():
    remote = {"points": [
        {"x": "12", "y": "0.5000", "state": True, "converged": True, "eps": 1e-10, "obs": True, "obs_version": "v2",
         "error": None, "values": {"S_mid": 0.41}},
        {"x": "24", "y": "0.5000", "state": True, "converged": False, "eps": 1e-3, "obs": False, "error": None}],
        "planned": [["12", "0.5000"], ["48", "0.5000"], ["48", "1.0000"], ["24", "1.0000"]]}
    local = {"points": [
        {"x": "12", "y": "0.5000", "state": True, "converged": False, "eps": 1e-3, "obs": True, "obs_version": "v1",
         "error": None},                                                          # older copy: remote wins
        {"x": "12", "y": "1.0000", "state": True, "converged": False, "eps": 1e-3, "maxiter": 30, "convtol": 1e-9,
         "obs": True, "obs_version": "v1", "error": None},                       # gathered, obs from an old script
        {"x": "96", "y": "0.5000", "state": True, "converged": True, "eps": 1e-10, "maxiter": 30, "convtol": 1e-9,
         "obs": True, "obs_version": "v2", "error": None}]}                      # gathered, up to date
    queue = [
        {"ClusterId": 7, "ProcId": 0, "JobStatus": 2, "BHC_stage": "ite", "BHC_x": "24", "BHC_y": "0.5000"},
        {"ClusterId": 7, "ProcId": 1, "JobStatus": 5, "BHC_stage": "ite", "BHC_x": "48", "BHC_y": "0.5000",
         "HoldReason": "Error from slot: failed to transfer output"},
        {"ClusterId": 9, "ProcId": 0, "JobStatus": 1, "BHC_stage": "ite", "BHC_x": "64", "BHC_y": "0.5000"}]
    history = [{"ClusterId": 5, "ProcId": 3, "JobStatus": 4, "ExitCode": 1, "CompletionDate": 100, "BHC_stage": "ite",
                "BHC_x": "48", "BHC_y": "1.0000"},
               {"ClusterId": 4, "ProcId": 0, "JobStatus": 4, "ExitCode": 0, "CompletionDate": 90, "BHC_stage": "ite",
                "BHC_x": "12", "BHC_y": "0.5000", "RemoteWallClockTime": 5400.0, "NumJobStarts": 2,
                "RequestMemory": 6144, "ResidentSetSize": 3145728}]
    recs = {(p["x"], p["y"]): p for p in merge(remote, local, queue, history, "v2")}
    got = {k: (p["state"], p["obs"]) for k, p in recs.items()}
    want = {("12", "0.5000"): ("done", "done"), ("12", "1.0000"): ("unconverged", "outdated"),
            ("24", "0.5000"): ("running", "none"), ("48", "0.5000"): ("held", "none"),
            ("48", "1.0000"): ("failed", "none"), ("24", "1.0000"): ("none", "none"),
            ("64", "0.5000"): ("idle", "none"), ("96", "0.5000"): ("done", "done")}
    assert got == want, f"\n got  {got}\n want {want}"
    assert [r["x"] for r in merge(remote, local, queue, history, "v2")][:2] == ["12", "12"]   # sorted numerically
    assert recs[("12", "0.5000")]["where"] == ["laptop", "access point"] and recs[("12", "0.5000")]["values"]["S_mid"] == 0.41
    j = recs[("12", "0.5000")]["job"]   # finished job attached to a done point
    assert j["id"] == "4.0" and j["runtime"] == 5400.0 and j["starts"] == 2 and j["mem_peak"] == 3072, j
    assert recs[("96", "0.5000")]["job"] is None   # no history job: no info
    assert recs[("12", "1.0000")]["where"] == ["laptop"] and not recs[("12", "1.0000")]["on_remote"]
    # submit decisions (MAXITER 30 / 60, CONVTOL 1e-9)
    assert needs_run(recs[("24", "1.0000")], 30, 1e-9) == "run"
    assert needs_run(recs[("96", "0.5000")], 30, 1e-9) is None              # converged
    assert needs_run(recs[("12", "1.0000")], 30, 1e-9) is None              # unconverged, same settings
    assert needs_run(recs[("12", "1.0000")], 60, 1e-9) == "resume"          # more steps: continue the state
    assert needs_run(recs[("12", "1.0000")], 30, 1e-10) == "rerun"          # only a smaller CONVTOL
    stopped = dict(recs[("12", "1.0000")], stopped="step 4: DomainError", nsteps=3)
    assert needs_run(stopped, 30, 1e-9) == "resume"                         # stopped early: continue within maxiter
    assert needs_run(dict(stopped, nsteps=30), 30, 1e-9) is None            # ... unless maxiter is used up
    assert needs_run(recs[("24", "0.5000")], 60, 1e-9) is None              # in the queue
    assert needs_run(recs[("96", "0.5000")], 30, 1e-9, force=True) == "run"
    assert sections("@@A\n1\n2\n@@B\n@@END\n") == {"A": "1\n2", "B": "", "END": ""}
    assert parse_json_section("warning\n[1,2]\n", None) == [1, 2]
    # observables jobs of several points (BHC_points): a running chunk applies to each of its points, a finished one
    # is attached to them
    assert job_points({"BHC_points": "12_0.5000,24_0.5000"}) == [("12", "0.5000"), ("24", "0.5000")]
    assert job_points({"BHC_x": "12", "BHC_y": "0.5000"}) == [("12", "0.5000")] and job_points({}) == []
    q2 = queue + [{"ClusterId": 11, "ProcId": 0, "JobStatus": 2, "BHC_stage": "obs", "BHC_points": "24_0.5000,12_1.0000"}]
    h2 = history + [{"ClusterId": 10, "ProcId": 1, "JobStatus": 4, "ExitCode": 1, "CompletionDate": 95, "BHC_stage": "obs",
                     "BHC_points": "12_0.5000,48_1.0000", "RemoteWallClockTime": 900.0}]
    r2 = {(p["x"], p["y"]): p for p in merge(remote, local, q2, h2, "v2")}
    assert r2[("24", "0.5000")]["obs"] == "running" and r2[("12", "1.0000")]["obs"] == "running"
    assert r2[("24", "0.5000")]["obs_job"]["id"] == "11.0"
    assert r2[("12", "0.5000")]["obs"] == "done" and r2[("12", "0.5000")]["obs_job"]["id"] == "10.1"   # its point ok, another failed
    assert r2[("48", "1.0000")]["obs"] == "none"                     # no state: not "failed"
    assert point_constraint("12", "0.5000") == \
        '((BHC_x =?= "12" && BHC_y =?= "0.5000") || stringListMember("12_0.5000", BHC_points) =?= true)'
    # progress: a job of the old run_julia.sh (no markers) hanging in Pkg.instantiate
    old_out = "Host: x\nWelcome to Julia!\nNow installing Juliaup\nJulia was successfully installed\nJulia 1.12.6 (juliaup), HOME = /tmp/k"
    pr = parse_progress(old_out, "info: downloading installer\n   Configure Default Julia version set to '1.12.6'.")
    assert pr["phase"] == "setup: Pkg.instantiate" and pr["phase_since"] is None and pr["iteration"] is None, pr
    # markers and time stamps: setup, then the warm-up (explicit steps) and the implicit steps
    new_out = ("== 10:00:00 setup: waiting for the setup lock\n== 10:00:00 setup: julia install\nJulia 1.12.6 (juliaup)\n"
               "== 10:00:05 setup: Pkg.instantiate (attempt 1 of 3)\n")
    pr = parse_progress(new_out, "  Installed X\n")
    assert (pr["phase"], pr["phase_since"]) == ("setup: Pkg.instantiate (attempt 1 of 3)", "10:00:05"), pr
    warm_err = ("[ Info: 10:08:59 Warm-up: 100 explicit steps\n"
                "[ Info: 10:09:00 Iteration 1, cap = 8\n[ Info: 10:09:01 \x1b[36mPartition function\x1b[39m\n"
                "[ Info: 10:09:40 Convergence error: (E, dE) = (-0.28, 0.25)\n"
                "[ Info: 10:09:41 Iteration 2, cap = 8\n[ Info: 10:09:41 Normalization filter\n")
    run = new_out + "== 10:08:50 julia hpc/RandomGoldenChain_HybridITE.jl 24 0.5000\n"
    pr = parse_progress(run, warm_err)
    assert (pr["phase"], pr["stage"], pr["iteration"], pr["step"], pr["step_since"], pr["dE"]) == \
        ("ITE", "Warm-up", 2, "Normalization filter", "10:09:41", 0.25), pr
    impl_err = warm_err + ("[ Info: 10:20:00 Implicit: at most 30 steps\n[ Info: 10:20:01 Iteration 1, cap = 16\n"
                           "[ Info: 10:20:30 Convergence error: (E, dE) = (-0.70, 1e-4)\n")
    pr = parse_progress(run, impl_err)
    assert (pr["stage"], pr["iteration"], pr["cap"], pr["step"], pr["dE"]) == ("Implicit", 1, 16, "Convergence error", 1e-4), pr
    pr = parse_progress(run + "== 11:00:00 julia hpc/observables_RandomGoldenChain_HybridITE.jl 24 0.5000\n", impl_err)
    assert (pr["phase"], pr["phase_since"]) == ("observables", "11:00:00"), pr
    dump = ("@@JOB 7.1 ite 12 0.5000\n@@OUT\n" + old_out + "\n\n@@ERR\n\n"
            "@@JOB 7.2 ite 24 0.5000\n@@OUT\n" + new_out + "\n@@ERR\n" + warm_err + "\n@@END\n")
    jobs = parse_progress_dump(dump)
    assert [(j["id"], j["x"], j["phase"]) for j in jobs] == [("7.1", "12", "setup: Pkg.instantiate"),
                                                              ("7.2", "24", "setup: Pkg.instantiate (attempt 1 of 3)")]
    # stall flag: 27 s CPU in 19 h
    ji = job_info({"ClusterId": 1, "ProcId": 0, "JobStatus": 2, "JobCurrentStartDate": 1000, "RemoteUserCpu": 20,
                   "RemoteSysCpu": 7, "RequestCpus": 8}, now=1000 + 19 * 3600)
    assert ji["stalled"] and ji["cpus"] == 8
    ji = job_info({"ClusterId": 1, "ProcId": 0, "JobStatus": 2, "JobCurrentStartDate": 1000, "RemoteUserCpu": 3600 * 7,
                   "RequestCpus": 8}, now=1000 + 3600)
    assert not ji["stalled"] and abs(ji["cores_used"] - 7) < 1e-9
    # memory: an out-of-memory hold (peak above the request) and a running job
    ji = job_info({"ClusterId": 1, "ProcId": 0, "JobStatus": 5, "RequestMemory": 6144, "ResidentSetSize": 7500000,
                   "ResidentSetSize_RAW": 6227456})
    assert ji["mem_frac"] > 1 and "mem_now" not in ji
    ji = job_info({"ClusterId": 1, "ProcId": 0, "JobStatus": 2, "JobCurrentStartDate": 1000, "RequestMemory": 8192,
                   "ResidentSetSize": 2500000, "ResidentSetSize_RAW": 2171020}, now=2000)
    assert ji["mem_peak"] == 2442 and abs(ji["mem_frac"] - 2442 / 8192) < 1e-12 and abs(ji["mem_now"] - 2171020 / 1024) < 1e-9
    assert "mem_req" not in job_info({"ClusterId": 1, "ProcId": 0, "JobStatus": 1})
    # ---- tag, files, grid and parameters
    fixed = {"TAU_WARM": "5.0", "DTAU_WARM": "0.05", "D_WARM": "8", "DTAU": "1.0", "MAXD": "16"}
    tag = rgc_tag(fixed)
    assert tag == "L-a_tw5.0_dtw0.05_Dw8_dt1.0_D16", tag
    ctag = rgc_tag({**fixed, "FILTER_CAP": "1.0"})
    assert ctag == "L-a_tw5.0_dtw0.05_Dw8_dt1.0_D16_fc1.0", ctag
    assert rgc_tag({**fixed, "FILTER_CAP": ""}) == tag
    assert axes_of("RGC") == ("L", "a")
    assert point_file("RGC", tag, "24", "0.5000") == f"data/RandomGoldenChain_HybridITE/{tag}/L24/a0.5000.jld2"
    assert point_file("RGC", tag, "24", "0.5000", "_obs.csv") == f"data/RandomGoldenChain_HybridITE/{tag}/L24/a0.5000_obs.csv"
    assert Dashboard._grid("RGC", {"LS": "12 24.0", "AS": "0.5 1"}) == \
        [("12", "0.5000"), ("12", "1.0000"), ("24", "0.5000"), ("24", "1.0000")]
    assert RE_POINT.match("24") and RE_POINT.match("0.5000") and not RE_POINT.match("0.5") and not RE_POINT.match("2;rm")
    assert "SEED" in script_params("RGC", "submit") and "TAU_WARM" in script_params("RGC", "submit")
    assert "LMIN" in script_params("RGC", "plot") and "LMIN" not in script_params("RGC", "submit")
    # the parameters must give the selected sweep's tag
    d = Dashboard.__new__(Dashboard)
    v = d._values("RGC", tag, {**fixed, "MAXITER": "60", "LS": "12 24"}, "submit")
    assert v["TAG"] == tag and v["MAXITER"] == "60" and "LS" not in v
    v = d._values("RGC", ctag, {**fixed, "FILTER_CAP": "1.0"}, "submit")
    assert v["TAG"] == ctag and v["FILTER_CAP"] == "1.0"
    assert d._values("RGC", tag, {**fixed, "FILTER_CAP": ""}, "submit")["FILTER_CAP"] == ""   # no cap, not the default
    for bad in ({**fixed, "MAXD": "32"}, {**fixed, "FILTER_CAP": "1.0"}, {**fixed, "FILTER_CAP": "1;rm"}, {k: x for k, x in fixed.items() if k != "DTAU"}, {**fixed, "MAXITER": "3;rm"}):
        try:
            d._values("RGC", tag, bad, "submit")
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    v = d._values("RGC", tag, {**fixed, "LMIN": "24", "MAXITER": "60"}, "plot")
    assert v["LMIN"] == "24" and "MAXITER" not in v
    # ---- RTFIM: tags with symmetry and device, the GPU time limit, runs that reached it
    rt = {**fixed, "MAXD": "32", "FILTER_CAP": "1.0", "SYMMETRY": "Z2", "DEVICE": "gpu"}
    rtag = rtfim_tag(rt)
    assert rtag == "L-W_Z2_gpu_tw5.0_dtw0.05_Dw8_dt1.0_D32_fc1.0", rtag
    assert point_file("RTFIM", rtag, "16", "0.8000") == f"data/RTFIM_HybridITE/{rtag}/L16/W0.8000.jld2"
    assert Dashboard._grid("RTFIM", {"LS": "8", "WS": "0.4 0.8", "AS": "1"}) == [("8", "0.4000"), ("8", "0.8000")]
    v = d._values("RTFIM", rtag, rt, "submit")
    assert v["TIME_LIMIT"] == "14400" and v["SYMMETRY"] == "Z2" and v["DEVICE"] == "gpu"
    assert d._values("RTFIM", rtag, {**rt, "TIME_LIMIT": "3600"}, "submit")["TIME_LIMIT"] == "3600"
    assert "TIME_LIMIT" not in d._values("RTFIM", rtfim_tag({**rt, "DEVICE": "cpu"}), {**rt, "DEVICE": "cpu"}, "submit")
    assert "TIME_LIMIT" not in d._values("RTFIM", rtag, rt, "recompute_obs")
    for bad in ({**rt, "TIME_LIMIT": "14401"}, {**rt, "TIME_LIMIT": "60"}, {**rt, "SYMMETRY": "none"}, {**rt, "DEVICE": "tpu"}):
        try:
            d._values("RTFIM", rtag, bad, "submit")
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    cut = {"points": [{"x": "16", "y": "0.8000", "state": True, "converged": False, "eps": 1e-3, "maxiter": 30, "convtol": 1e-7,
                       "nsteps": 12, "stopped": "time limit reached after 12 implicit steps", "obs": True, "obs_version": "",
                       "labels": {"host": "n1"}, "error": None},
                      {"x": "32", "y": "0.8000", "state": True, "converged": False, "eps": None, "maxiter": 30, "convtol": 1e-7,
                       "nsteps": 0, "stopped": "interrupted after 0 implicit steps", "obs": False, "error": None}]}
    for p in merge({"points": []}, cut, [], [], "v1"):
        assert p["state"] == "unconverged" and p["out_of_time"] and "Submit continues it" in p["reason"], p
        assert needs_run(p, 30, 1e-7) == "resume"
    assert merge({"points": []}, cut, [], [], "v1")[0]["obs"] == "outdated"     # cost only: the averages are still missing
    assert not out_of_time("step 4: DomainError") and not out_of_time(None)
    d.args = argparse.Namespace(gather_dest="/x")
    assert d.compare_file("RTFIM", "entropy") == "/x/plots/RTFIM_HybridITE_compare_entropy.png"
    assert d.plot_file("RGC", tag) == f"/x/plots/RandomGoldenChain_HybridITE_{tag}.png"
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host")
    ap.add_argument("--port")
    ap.add_argument("--user")
    ap.add_argument("--remote-dir")
    ap.add_argument("--julia", default=None)
    ap.add_argument("--local-julia", default="julia")
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--local", default=None)
    ap.add_argument("--gather-dest", default=REPO)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.local:
        args.local = os.path.abspath(args.local)
        args.host, args.port, args.user, args.remote_dir = "local", "0", "local", args.local
    else:
        resolve_connection(args)
    if args.julia is None:
        with open(os.path.join(REPO, "Manifest.toml")) as f:
            version = re.search(r'^julia_version = "(.*)"', f.read(), re.M).group(1)
        args.julia = "julia" if args.local else f"$HOME/.juliaup/bin/julia +{version}"
    args.gather_dest = os.path.abspath(args.gather_dest)
    dash = Dashboard(args)
    if not dash.remote.connect():
        sys.exit("Could not connect to the access point (on the university network or VPN? right password?)")
    server = ThreadingHTTPServer(("127.0.0.1", args.http_port), make_handler(dash))
    url = f"http://localhost:{args.http_port}"
    print(f"Dashboard on {url}  (Ctrl-C to stop; jobs keep running on the cluster)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
