"""Stop 훅: 마지막 실행 뒤 .py·configs/*.yaml이 바뀌었을 때만 unittest를 돌리고, 실패하면 exit 2로 알린다.

같은 파일 상태에서는 결과와 상관없이 다시 돌리지 않는다(실패는 한 번만 알린다).
상태 파일은 .git/ 안에 두어 커밋되지 않게 한다.
"""
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
STATE = os.path.join(ROOT, ".git", "claude_test_gate")
SKIP = {"data", "outputs", "weights", "__pycache__"}


def fingerprint() -> str:
    h = hashlib.sha1()
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(x for x in dirs if x not in SKIP and not x.startswith("."))
        rel = os.path.relpath(d, ROOT).replace("\\", "/")
        for f in sorted(files):
            if f.endswith(".py") or (rel == "configs" and f.endswith(".yaml")):
                st = os.stat(os.path.join(d, f))
                h.update(f"{rel}/{f}|{st.st_mtime_ns}|{st.st_size}\n".encode())
    return h.hexdigest()


def main() -> int:
    if json.load(sys.stdin).get("stop_hook_active"):
        return 0
    fp = fingerprint()
    if os.path.exists(STATE) and open(STATE).read() == fp:
        return 0
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                       cwd=ROOT, capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, text=True, encoding="utf-8", errors="replace")
    with open(STATE, "w") as f:
        f.write(fp)
    if r.returncode == 0:
        return 0
    sys.stderr.reconfigure(encoding="utf-8")  # 한글 Windows 기본 cp949 대신 utf-8로 내보낸다
    sys.stderr.write("단위 테스트 실패 (python -m unittest discover -s tests -t .):\n" + r.stderr[-4000:])
    return 2


if __name__ == "__main__":
    sys.exit(main())
