# -*- coding: utf-8 -*-
"""
在 Colab VM 上執行的小幫手。由 colab_sim.sh 透過 `colab exec -f remote_runner.py --env ...` 送上去，
所有參數都走環境變數（--env 會用 repr 安全地寫進 os.environ），不拼接 shell 字串。

BIONICS_OP:
  extract   解開 /content/bionics_bundle.tgz 到 /content/bionics/code（先清掉舊程式碼）
  run       前台跑：輸出逐行串流回本機，同時寫 runs/<id>/run.log，結束碼回傳給 colab exec
  start     背景跑（start_new_session），立即返回；用 tail / ps 查看
  child     （內部）start 啟動的子行程：真正跑腳本並記錄結束碼
  tail      看某個 run 的最後 N 行與狀態（BIONICS_RUN_ID 空 = 最新一個）
  ps        列出所有 run 與狀態
  pack      把 runs/<id>/ 打包成 out/<id>.tgz，供本機 colab download
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = os.environ.get("BIONICS_REMOTE_DIR", "/content/bionics")
CODE = os.path.join(ROOT, "code")
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(ROOT, "out")
E = os.environ


def _args():
    n = int(E.get("BIONICS_ARGC", "0"))
    return [E["BIONICS_ARG_%d" % i] for i in range(n)]


def _latest():
    if not os.path.isdir(RUNS):
        return None
    ids = sorted(os.listdir(RUNS), key=lambda r: os.path.getmtime(os.path.join(RUNS, r, "job.json"))
                 if os.path.exists(os.path.join(RUNS, r, "job.json")) else 0)
    return ids[-1] if ids else None


def _status(rid):
    d = os.path.join(RUNS, rid)
    ec = os.path.join(d, "exit_code")
    if os.path.exists(ec):
        return "exit=" + open(ec).read().strip()
    pidf = os.path.join(d, "pid")
    if os.path.exists(pidf):
        try:
            os.kill(int(open(pidf).read()), 0)
            return "running"
        except (OSError, ValueError):
            return "dead(no exit code)"
    return "running"


def _env_for_child():
    env = dict(os.environ)
    pp = [os.path.join(CODE, "sim"), os.path.join(CODE, "colab")]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    env["PYTHONUNBUFFERED"] = "1"
    for k in [k for k in env if k.startswith("BIONICS_ARG")]:
        env.pop(k)
    return env


def _prepare(rid, script, args):
    d = os.path.join(RUNS, rid)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(CODE, script)
    if not os.path.isfile(path):
        sys.exit("[bionics] 找不到腳本 %s（先跑 colab_sim.sh sync？）" % path)
    with open(os.path.join(d, "job.json"), "w") as f:
        json.dump(dict(script=script, args=args, started=time.strftime("%Y-%m-%d %H:%M:%S")), f,
                  ensure_ascii=False)
    return d, [sys.executable, "-u", path] + args


def op_extract():
    tgz = E.get("BIONICS_BUNDLE") or os.path.join(os.path.dirname(ROOT), "bionics_bundle.tgz")
    if os.path.isdir(CODE):
        shutil.rmtree(CODE)
    os.makedirs(CODE)
    with tarfile.open(tgz) as t:
        t.extractall(CODE, filter="data") if sys.version_info >= (3, 12) else t.extractall(CODE)
    os.remove(tgz)
    n = sum(len(fs) for _, _, fs in os.walk(CODE))
    print("[bionics] 程式碼已同步到 %s（%d 個檔案）" % (CODE, n))


def op_run():
    rid = E["BIONICS_RUN_ID"]
    d, cmd = _prepare(rid, E["BIONICS_SCRIPT"], _args())
    print("[bionics] run %s: %s" % (rid, " ".join(cmd[2:])), flush=True)
    with open(os.path.join(d, "run.log"), "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=d, env=_env_for_child(), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        with open(os.path.join(d, "pid"), "w") as f:
            f.write(str(p.pid))
        for line in p.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        rc = p.wait()
    with open(os.path.join(d, "exit_code"), "w") as f:
        f.write(str(rc))
    print("[bionics] run %s 結束，exit=%d" % (rid, rc), flush=True)
    if rc:
        sys.exit(rc)


def op_start():
    rid = E["BIONICS_RUN_ID"]
    d, _ = _prepare(rid, E["BIONICS_SCRIPT"], _args())
    env = _env_for_child()
    env.update(BIONICS_OP="child", BIONICS_RUN_ID=rid)
    with open(os.path.join(d, "runner.log"), "w") as f:
        p = subprocess.Popen([sys.executable, os.path.join(CODE, "colab", "remote_runner.py")],
                             cwd=d, env=env, stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    print("[bionics] 背景啟動 run %s（pid %d）。查看：colab_sim.sh tail %s" % (rid, p.pid, rid))


def op_child():
    rid = E["BIONICS_RUN_ID"]
    d = os.path.join(RUNS, rid)
    job = json.load(open(os.path.join(d, "job.json")))
    cmd = [sys.executable, "-u", os.path.join(CODE, job["script"])] + job["args"]
    with open(os.path.join(d, "run.log"), "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=d, env=_env_for_child(), stdout=log, stderr=subprocess.STDOUT)
        with open(os.path.join(d, "pid"), "w") as f:
            f.write(str(p.pid))
        rc = p.wait()
    with open(os.path.join(d, "exit_code"), "w") as f:
        f.write(str(rc))


def op_tail():
    rid = E.get("BIONICS_RUN_ID") or _latest()
    if not rid:
        sys.exit("[bionics] 還沒有任何 run")
    n = int(E.get("BIONICS_TAIL_N", "30"))
    log = os.path.join(RUNS, rid, "run.log")
    lines = open(log, encoding="utf-8", errors="replace").read().splitlines() if os.path.exists(log) else []
    print("[bionics] run %s  狀態=%s  共 %d 行" % (rid, _status(rid), len(lines)))
    for line in lines[-n:]:
        print(line)


def op_ps():
    if not os.path.isdir(RUNS) or not os.listdir(RUNS):
        print("[bionics] 還沒有任何 run")
        return
    for rid in sorted(os.listdir(RUNS)):
        try:
            job = json.load(open(os.path.join(RUNS, rid, "job.json")))
        except (OSError, ValueError):
            job = {}
        print("%-22s %-20s %s %s" % (rid, _status(rid), job.get("script", "?"), " ".join(job.get("args", []))))


def op_pack():
    rid = E.get("BIONICS_RUN_ID") or _latest()
    if not rid:
        sys.exit("[bionics] 還沒有任何 run")
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, rid + ".tgz")
    with tarfile.open(out, "w:gz") as t:
        t.add(os.path.join(RUNS, rid), arcname=rid)
    print("BIONICS_PACK=%s" % out)


OPS = dict(extract=op_extract, run=op_run, start=op_start, child=op_child, tail=op_tail, ps=op_ps,
           pack=op_pack)

if __name__ == "__main__" or E.get("BIONICS_OP"):
    op = E.get("BIONICS_OP", "")
    if op not in OPS:
        sys.exit("[bionics] 未知 BIONICS_OP=%r" % op)
    OPS[op]()
