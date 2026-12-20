"""selftest 用：把收到的參數以 JSON 印出；--fail N 時以 N 結束。"""
import json
import sys

print(json.dumps(sys.argv[1:], ensure_ascii=False))
if len(sys.argv) > 2 and sys.argv[1] == "--fail":
    sys.exit(int(sys.argv[2]))
