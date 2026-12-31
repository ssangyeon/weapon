"""Linux-only child. Only code and test inputs enter this process."""

import contextlib
import io
import json
import os
import sys
from pathlib import Path


def main():
    # The worker uses the same Landlock + seccomp policy as the existing B200 evaluator.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from local_ct._isolated_worker import lockdown

    lockdown(sys.argv[1])
    os.write(1, b"MIX_SAFE\n")
    code, entry, inputs = json.load(sys.stdin)
    out = []
    try:
        source = compile(code, "<submission>", "exec")
        for inp in inputs:
            ns = {"__name__": "__main__"}
            sys.stdin = io.TextIOWrapper(io.BytesIO(b"" if entry else inp.encode()))
            buf = io.BytesIO()
            writer = io.TextIOWrapper(buf, encoding="utf8", write_through=True)
            with contextlib.redirect_stdout(writer):
                try:
                    exec(source, ns)
                except SystemExit as e:
                    if e.code not in (0, None) or entry:
                        raise
                if entry:
                    answer = ns[entry](*inp)
                else:
                    writer.flush()
                    answer = buf.getvalue().decode("utf8")
            out.append(answer)
        result = json.dumps(out, allow_nan=False, separators=(",", ":")).encode()
        if len(result) > 61500:
            raise ValueError
    except BaseException:
        result = b"null"
    os.write(1, result)


if __name__ == "__main__":
    main()
