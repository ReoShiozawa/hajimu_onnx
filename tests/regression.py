"""Generate tiny ONNX protobuf fixtures; all inference runs in nihongo."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
runtime = Path(sys.argv[1]).resolve()


def varint(n):
    return bytes([n]) if n < 128 else bytes([128 | (n & 127)]) + varint(n >> 7)


def field(k, value):
    if isinstance(value, int):
        return varint(k * 8) + varint(value)
    if isinstance(value, str):
        value = value.encode()
    return varint(k * 8 + 2) + varint(len(value)) + value


def port(name, dtype=1, dims=("N", 2)):
    shape = b"".join(field(1, field(1 if isinstance(d, int) else 2, d)) for d in dims)
    tensor = field(1, dtype) + field(2, shape)
    return field(1, name) + field(2, field(1, tensor))


def node(op, inputs, output):
    return field(1, b"".join(field(1, x) for x in inputs) + field(2, output) + field(4, op))


def model(nodes, inputs, outputs):
    graph = nodes + field(2, "test")
    graph += b"".join(field(11, x) for x in inputs) + b"".join(field(12, y) for y in outputs)
    return field(1, 8) + field(7, graph) + field(8, field(2, 17))


pair = model(node("Add", ["x", "y"], "sum") + node("Mul", ["x", "y"], "product"),
             [port("x"), port("y")], [port("sum"), port("product")])
sample = root / "examples/pair.onnx"
if sys.argv[1] == "--generate":
    sample.write_bytes(pair)
    sys.exit()
assert sample.read_bytes() == pair


def execute(path, expected):
    r = subprocess.run([runtime.as_posix(), path.as_posix()], cwd=root, encoding="utf-8",
                       errors="replace", capture_output=True, timeout=30)
    assert r.returncode == 0 and r.stdout.splitlines() == expected, (r.stdout, r.stderr, expected)


execute(root / "examples/quickstart.jp", ["[6, 8]", "[8, 15]"])
with tempfile.TemporaryDirectory(dir=root / ".deps") as tmp:
    folder = Path(tmp)
    program = folder / "test.jp"

    def run(source, expected):
        program.write_text(f'取り込む "{root.as_posix()}/hajimu_onnx.hjp" として P\n' + source,
                           encoding="utf-8")
        execute(program, expected)

    start = 'var m = P["load_model"]("examples/pair.onnx")\n'
    run(start + """
print(P["ランタイム版"]())
print(P["入力情報"](m)[0])
print(P["outputs"](m)[1][0])
var f = [["y",[2,2],[4,5,6,7]],["x",[2,2],[1,2,3,4]]]
var v = P["run"](m,f)
print(v[0][2])
print(v[0][3])
print(v[1][3])
print(P["指定推論"](m,f,["product"])[0][3])
print(P["run_selected"](m,f,["product","sum"])[1][0])
print(P["close"](m))
""", ["1.23.2", "[x, float32, [-1, 2], [N, ]]", "product", "[2, 2]",
      "[5, 7, 9, 11]", "[4, 10, 18, 28]", "[4, 10, 18, 28]", "sum", "真"])

    run(start + f"""
var other = P["バイト読込"]({list(pair)})
print(P["close"](m))
print(P["run"](other,[["x",[0,2],[]],["y",[0,2],[]]])[0][2])
print(P["run"](other,[["x",[1,2],[1,2]],["y",[1,2],[2,3]]])[1][3])
print(P["解放"](other))
""", ["真", "[0, 2]", "[2, 6]", "真"])

    run(start + """
var f = [["x",[1,2],型変換(ベクトル([1.5,2]),"f32")],["y",[1,2],型変換(ベクトル([2,3]),"i64")]]
print(P["入力検証"](m,f))
print(P["推論"](m,f)[1][3])
P["validate_inputs"](m,[["x",[1,2],ベクトル([1])],["y",[1,2],[3,4]]])
print(P["last_error"]()!="")
P["run"](m,[["x",[1,2],型変換(ベクトル([1,0]),"bool")],["y",[1,2],[3,4]]])
print(P["last_error"]()!="")
print(P["validate_inputs"](m,f))
print(P["last_error"]()=="")
P["close"](m)
""", ["真", "[3, 6]", "真", "真", "真", "真"])

    dynamic = folder / "empty.onnx"
    dynamic.write_bytes(model(node("Identity", ["x"], "y"),
                              [port("x",1,("N","D"))], [port("y",1,("N","D"))]))
    run(f'var m = P["load_model"]("{dynamic.as_posix()}")\n' + """
P["入力検証"](m,[["x",[0,16777217],[]]])
print(P["last_error"]())
print(P["入力検証"](m,[["x",[0,2],[]]]))
P["close"](m)
""", ["テンソルが大きすぎます", "真"])

    x = '["x",[1,2],[1,2]]'
    y = '["y",[1,2],[3,4]]'
    failures = ['P["モデル読込"]("missing.onnx")', 'P["load_model"]("Makefile")',
                'P["inputs"](0)', 'P["run"](m,[])', 'P["load_bytes"]([])',
                'P["load_bytes"]([256])', 'P["load_bytes"]([1,2,3])']
    for bad in [y, '["z",[1,2],[1,2]]', '["x",[],[1]]', '["x",[1,3],[1,2,3]]',
                '["x",[2,2],[1,2,3,4]]', '["x",[-1,2],[]]', '["x",[1.5,2],[]]',
                '["x",[1,2],[1]]', '["x",[1,2],["a",2]]', '["x"]']:
        failures.append(f'P["run"](m,[{bad},{y}])')
    for names in ['[]', '["bad"]', '["sum","sum"]']:
        failures.append(f'P["run_selected"](m,[{x},{y}],{names})')
    failures += ['P["解放"](m)\nP["close"](m)', 'P["出力情報"](m)', 'P["run"](m,[])']
    run(start + ''.join(call + '\nprint(P["エラー"]()!="")\n' for call in failures)
        + 'print(P["error_info"]()[0])\nprint(P["runtime_version"]())\nprint(P["last_error"]()=="")',
        ["真"] * len(failures) + ["hajimu_onnx", "1.23.2", "真"])

    div = folder / "div.onnx"
    div.write_bytes(model(node("Div", ["x", "y"], "z"),
                          [port("x"), port("y")], [port("z")]))
    run(f'var m = P["load_model"]("{div.as_posix()}")\n' + """
print(P["validate_inputs"](m,[["x",[1,2],[1,2]],["y",[1,2],[0,2]]]))
P["run"](m,[["x",[1,2],[1,2]],["y",[1,2],[0,2]]])
print(P["エラー情報"]()[3])
print(P["run"](m,[["x",[1,2],[1,2]],["y",[1,2],[2,2]]])[0][3])
print(P["last_error"]()=="")
""", ["真", "非有限の出力です", "[0.5, 1]", "真"])

    for dtype, value, expected in [
        (1, "2.5", "2.5"), (2, "255", "255"), (3, "-128", "-128"),
        (4, "65535", "65535"), (5, "-32768", "-32768"), (6, "-2", "-2"),
        (7, "-123", "-123"), (8, '"日本語"', "日本語"), (9, "真", "真"),
        (10, "1.5", "1.5"), (11, "2.25", "2.25"), (12, "17", "17"),
        (13, "42", "42"), (16, "1.5", "1.5")]:
        file = folder / "恒等.onnx"
        file.write_bytes(model(node("Identity", ["x"], "y"),
                               [port("x", dtype, ())], [port("y", dtype, ())]))
        source = f'var m = P["load_model"]("{file.as_posix()}")\n'
        source += f'print(P["run"](m,[["x",[],[{value}]]])[0][3][0])\n'
        lines = [expected]
        if dtype == 9:
            source += 'print(P["run"](m,[["x",[],型変換(ベクトル([1]),"bool")]])[0][3][0])\n'
            lines.append("真")
        if dtype == 2:
            source += 'P["入力検証"](m,[["x",[],型変換(ベクトル([256]),"i32")]])\nprint(P["エラー"]()!="")\n'
            lines.append("真")
        for bad in {2: ["256", "-1", "1.5"], 7: ["9007199254740992"],
                    9: ["1"], 10: ["70000"], 8: ["42"]}.get(dtype, []):
            source += f'P["run"](m,[["x",[],[{bad}]]])\nprint(P["last_error"]()!="")\n'
            lines.append("真")
        run(source + 'P["close"](m)', lines)

print("PASS: quickstart, multi-I/O, metadata, validation, vectors, errors, lifecycle, 14 scalar types")
