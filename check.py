"""Run on every change (GitHub) and before every deploy: fails if the code or the bundle is broken."""
import base64, hashlib, py_compile, sys
import bundle

ok = True
for f in ("server.py", "bundle.py"):
    try:
        py_compile.compile(f, doraise=True)
        print("compiles:", f)
    except py_compile.PyCompileError as e:
        ok = False; print("FAILED to compile:", f, e)

bad = []
for name, digest in bundle.META["sha256"].items():
    if hashlib.sha256(base64.b64decode(bundle.FILES[name])).hexdigest() != digest:
        bad.append(name)
if bad:
    ok = False; print("bundle checksum mismatch:", bad)
else:
    print("bundle checksums OK:", len(bundle.META["sha256"]), "files")

sys.exit(0 if ok else 1)
