#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
離線測試用的假 `colab` 指令：只模擬 colab_sim.sh 用到的子指令，
把「遠端」當成本機路徑，exec 在本機 Python 裡跑（模仿 kernel 的 --env 前置與 SystemExit 結束碼）。
用法見 tests/selftest.sh。不會連網、不需要 Google 帳號。
"""
import json
import os
import shutil
import sys

STATE = os.environ.get("FAKE_COLAB_STATE", "/tmp/fake_colab_state.json")


def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save(s):
    json.dump(s, open(STATE, "w"))


def opt(argv, *names, default=None):
    for i, a in enumerate(argv):
        if a in names and i + 1 < len(argv):
            return argv[i + 1]
    return default


def main(argv):
    cmd, rest = argv[0], argv[1:]
    s = load()
    if cmd == "version":
        print("Version: fake")
    elif cmd == "sessions":
        print(json.dumps(s))
    elif cmd == "status":
        return 0 if opt(rest, "-s") in s else 1
    elif cmd == "new":
        s[opt(rest, "-s")] = dict(gpu=opt(rest, "--gpu", default="cpu")); save(s)
        print("[colab] created", opt(rest, "-s"))
    elif cmd == "stop":
        s.pop(opt(rest, "-s"), None); save(s)
    elif cmd == "upload":
        pos = [a for a in rest if not a.startswith("-") and a != opt(rest, "-s")]
        # 和真的 Jupyter contents API 一樣：父目錄不存在就失敗（不會自動建立）
        if not os.path.isdir(os.path.dirname(pos[1])):
            print("[colab] HTTP 500 Internal Server Error for PUT %s" % pos[1], file=sys.stderr); return 1
        shutil.copy(pos[0], pos[1])
    elif cmd == "download":
        pos = [a for a in rest if not a.startswith("-") and a != opt(rest, "-s")]
        shutil.copy(pos[0], pos[1])
    elif cmd == "install":
        print("[colab] (fake) install", rest)
    elif cmd == "exec":
        assert opt(rest, "-s") in s, "session not created"
        for i, a in enumerate(rest):
            if a == "--env":
                k, v = rest[i + 1].split("=", 1); os.environ[k] = v
        code = open(opt(rest, "-f", "--file")).read()
        try:
            exec(compile(code, "<kernel>", "exec"), {"__name__": "__main__"})
        except SystemExit as e:
            if e.code in (None, 0):
                return 0
            if isinstance(e.code, int):
                return e.code
            print(e.code, file=sys.stderr); return 1
    else:
        print("fake colab: unsupported", cmd, file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
