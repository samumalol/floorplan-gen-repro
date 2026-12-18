"""List the globals a pickle stream would import, without executing it.
Works on .npy object arrays (pickle after the npy header) and raw pickles."""
import sys, pickletools, io, collections
for path in sys.argv[1:]:
    with open(path, 'rb') as f:
        raw = f.read()
    start = 0
    if raw[:6] == b'\x93NUMPY':
        hlen = int.from_bytes(raw[8:10], 'little') if raw[6] == 1 else int.from_bytes(raw[8:12], 'little')
        start = (10 if raw[6] == 1 else 12) + hlen
        print(path, 'npy header:', raw[10 if raw[6]==1 else 12:start].decode('latin1').strip())
    globs = collections.Counter()
    try:
        last_strs = []
        for op, arg, pos in pickletools.genops(io.BytesIO(raw[start:])):
            if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE'):
                last_strs = (last_strs + [arg])[-2:]
            if op.name == 'GLOBAL':
                globs[arg] += 1
            elif op.name == 'STACK_GLOBAL':
                globs[' '.join(last_strs)] += 1
    except Exception as e:
        print('  (stopped scan:', type(e).__name__, str(e)[:80], ')')
    print('  globals:', dict(globs))
