"""Generate tiny ONNX protobuf fixtures; all inference runs in nihongo."""
from pathlib import Path
import shutil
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


def node(op, inputs, output, **attributes):
    body = b"".join(field(1, x) for x in inputs) + field(2, output) + field(4, op)
    for name, value in attributes.items():
        body += field(5, field(1, name) + field(3, value) + field(20, 2))
    return field(1, body)


def model(nodes, inputs, outputs, graph_doc=""):
    graph = nodes + field(2, "test")
    if graph_doc:
        graph += field(10, graph_doc)
    graph += b"".join(field(11, x) for x in inputs) + b"".join(field(12, y) for y in outputs)
    return field(1, 8) + field(7, graph) + field(8, field(2, 17))


pair = model(node("Add", ["x", "y"], "sum") + node("Mul", ["x", "y"], "product"),
             [port("x"), port("y")], [port("sum"), port("product")])
sample = root / "examples/pair.onnx"
if sys.argv[1] == "--generate":
    sample.write_bytes(pair)
    sys.exit()
assert sample.read_bytes() == pair


checks = 0


def execute(path, expected, cwd=root):
    global checks
    r = subprocess.run([runtime.as_posix(), path.as_posix()], cwd=cwd, encoding="utf-8",
                       errors="replace", capture_output=True, timeout=30)
    assert r.returncode == 0 and r.stdout.splitlines() == expected, (r.stdout, r.stderr, expected)
    checks += len(expected)


execute(root / "examples/quickstart.jp", ["[6, 8]", "[8, 15]"])
with tempfile.TemporaryDirectory(dir=root) as tmp:
    folder = Path(tmp)
    program = folder / "test.jp"

    # 依存ライブラリは元の場所から読み、モデルと実行場所だけを隔離する。
    (folder / "examples").mkdir()
    shutil.copyfile(sample, folder / "examples/pair.onnx")
    def example(name, expected):
        source = (root / "examples" / name).read_text(encoding="utf-8")
        plugin = (root / "hajimu_onnx.hjp").as_posix()
        (folder / name).write_text(source.replace("./hajimu_onnx.hjp", plugin), encoding="utf-8")
        execute(folder / name, expected, cwd=folder)

    example("advanced.jp", [
        "[[1001, 1000], [3, 3], [-1, 1]]",
        "[[0.731059, 0.268941], [0.5, 0.5], [0.119203, 0.880797]]",
        "[[[0, 0.731059]], [[0, 0.5]], [[1, 0.880797]]]",
    ])
    example("workflow.jp", [
        "[[0.875, 0.125], [0.175, 0.825], [0.525, 0.475]]",
        "[通常, 要確認, null]",
        "[通常, 要確認, 要確認]",
        "[[屋内, 夜間], [夜間], []]",
    ])

    def run(source, expected):
        program.write_text(f'取り込む "{root.as_posix()}/hajimu_onnx.hjp" として P\n' + source,
                           encoding="utf-8")
        execute(program, expected)

    start = 'var m = P["load_model"]("examples/pair.onnx")\n'
    batch_start = start + '''
var feed=[["y",[[4,5],[6,7],[0,-3]]],["x",[[1,2],[3,4],[9,1]]]]
'''
    run(batch_start + '''
print(P["run_batch"](m,feed,"product",2))
print(P["一括推論"](m,feed,"sum",1))
print(P["run_batch"](m,feed,"sum",4096))
print(P["top_k"]([[2,4,4,-3],[-2,-7,-2,0]],3))
var ids=["a","b","c"]
assert(ids[P["上位クラス"]([[1,8,8]],1)[0][0][0]]=="b","順位からクラスを取得できません")
print(P["softmax_rows"]([[1000,-1000],[-1000,-1000]]))
print(P["行別ソフトマックス"]([[1234]]))
print(P["close"](m))
''', ["[[4, 10], [18, 28], [0, -3]]", "[[5, 7], [9, 11], [9, -2]]", "[[5, 7], [9, 11], [9, -2]]",
      "[[[1, 4], [2, 4], [0, 2]], [[3, 0], [0, -2], [2, -2]]]", "[[1, 0], [0.5, 0.5]]", "[[1]]", "真"])

    def reject(prefix, calls):
        run(prefix + "".join(f'print(is_null({call}))\nprint(P["last_error"]()!="")\n'
                             for call in calls), ["真", "真"] * len(calls))

    run('''
var tableA=[[3,1,2],[-1,4,5]]
var tableB=P["align_scores"](tableA,["C","A","B"],["A","B","C"])
print(tableB)
print(tableA)
print(P["blend_scores"]([tableA,tableB],[0,2]))
print(P["blend_scores"]([[[2,4]],[[8,0]]],[2,1]))
print(P["blend_scores"]([[[10000000000000000]],[[1]],[[-10000000000000000]]],[1,1,1]))
print(P["blend_scores"]([[[0,0]],[[0,0]]],[0,1]))
print(P["sigmoid_scores"]([[-1000,0,1000],[-2,2,0]]))
print(P["class_labels"]([[0.5,0.5],[0.2,0.8]],["A","B"],0.5))
print(P["class_labels"]([[0.45,0.55],[0.75,0.25],[0.45,0.55]],["A","B"],0.75))
print(P["binary_labels"]([[0],[0.5],[1]],["N","Y"],1))
print(P["threshold_labels"]([[0,0.6,1],[0.1,0.59,0.99]],["A","B","C"],[0,0.6,1]))
print(P["class_labels"](P["softmax_rows"]([[5,0],[0,5],[2,2]]),["A","B"],0.9))
''', ["[[1, 2, 3], [4, 5, -1]]", "[[3, 1, 2], [-1, 4, 5]]", "[[1, 2, 3], [4, 5, -1]]",
      "[[4, 2.66667]]", "[[0.333333]]", "[[0, 0]]", "[[0, 0.5, 1], [0.119203, 0.880797, 0.5]]",
      "[A, B]", "[null, A, null]", "[N, N, Y]", "[[A, B, C], [A]]", "[A, B, null]"])

    reject("", [
        'P["align_scores"]([[1,2]],["a","a"],["a","b"])',
        'P["align_scores"]([[1,2]],["a","b"],["a","a"])',
        'P["align_scores"]([[1,2]],["a","b"],["a","c"])',
        'P["align_scores"]([[1,2]],["a","b"],["a"])',
        'P["align_scores"]([[1,null]],["a","b"],["b","a"])',
        'P["align_scores"]([[1]],[" "],[" "])',
        'P["blend_scores"]([],[])',
        'P["得点合成"]([[[1]],[[1,2]]],[1,1])',
        'P["blend_scores"]([[[1]],[[1],[2]]],[1,1])',
        'P["blend_scores"]([[[1]],[[2]]],[1,-1])',
        'P["blend_scores"]([[[1]],[[2]]],[0,0])',
        'P["blend_scores"]([[[1]],[[2]]],[1])',
        'P["blend_scores"]([[[1]],[[false]]],[1,0])',
        'P["sigmoid_scores"]([[1],[]])',
        'P["sigmoid_scores"]([[1,"1"]])',
        'P["class_labels"]([[1]],["A"],0.5)',
        'P["class_labels"]([[0,1],[0.4,0.4]],["A","B"],0.5)',
        'P["class_labels"]([[-1,2]],["A","B"],0.5)',
        'P["クラス判定"]([[0.5,0.5]],["A","A"],0.1)',
        'P["class_labels"]([[0.5,0.5]],["A","B"],1.1)',
        'P["binary_labels"]([[0.5,0.5]],["A","B"],0.5)',
        'P["binary_labels"]([[0.5]],["A"],0.5)',
        'P["binary_labels"]([[0.5],[2]],["A","B"],0.5)',
        'P["binary_labels"]([[0.5]],["A","B"],true)',
        'P["threshold_labels"]([[0.8,0.9]],["A","B"],[0.5])',
        'P["threshold_labels"]([[0.8,0.9]],["A","B"],[0.5,-1])',
        'P["threshold_labels"]([[0.8,0.9]],["A",null],[0.5,0.5])',
        'P["threshold_labels"]([[0.8,1.1]],["A","B"],[0.5,0.5])',
    ])

    bad_batch = [
        'P["行列推論"](m,[[1,2]],"sum",1)', 'P["run_batch"](0,feed,"sum",1)',
        'P["run_batch"](m,feed,"nope",1)', 'P["run_batch"](m,[],"sum",1)',
        'P["softmax_rows"]([])', 'P["softmax_rows"]([[]])', 'P["softmax_rows"]([[1],[2,3]])',
        'P["softmax_rows"]([[1,true]])', 'P["top_k"]([[1,"2"]],1)', 'P["top_k"]([[1]],2)',
        'P["top_k"]([[1]],0)', 'P["上位クラス"]([[1]],0.5)',
    ]
    for chunk in ["0", "1.5", "-1", "4097", "true"]:
        bad_batch.append(f'P["run_batch"](m,feed,"sum",{chunk})')
    for bad in ['["y",[[1,2]]]', '["z",[[1,2]]]', '["x"]', '["x",[]]',
                '["x",[[1,2],[3,4]]]', '["x",[[1]]]', '["x",[[1,null]]]']:
        bad_batch.append(f'P["run_batch"](m,[{bad},["y",[[1,2]]]],"sum",1)')
    reject(batch_start, bad_batch)

    def load_fixture(data):
        return f'var m=P["load_bytes"]({list(data)})\n'

    single = load_fixture(model(node("Identity", ["x"], "y"), [port("x")], [port("y")]))
    run(single + '''
var t=[["id","右","左"],["A",2,1],["B",4,3],["C",6,5]]
print(P["表推論"](m,t,["左","右"],"y",2))
print(P["run_table"](m,t,["右","左"],"y",1))
print(P["行列推論"](m,[[1.25,-2],[0,0]],"y",2))
print(P["run_matrix"](m,[[1,2]],"y",3))
print(P["close"](m))
''', ["[[1, 2], [3, 4], [5, 6]]", "[[2, 1], [4, 3], [6, 5]]",
      "[[1.25, -2], [0, 0]]", "[[1, 2]]", "真"])
    reject(single, [
        'P["run_matrix"](m,[],"y",1)', 'P["run_matrix"](m,[[1,2],[3]],"y",1)',
        'P["run_matrix"](m,[[1,2],[3,"4"]],"y",1)', 'P["run_matrix"](m,[[1,2,3]],"y",1)',
        'P["run_table"](m,[["x","x"],[1,2]],["x"],"y",1)',
        'P["run_table"](m,[["x","y"],[1,2]],["x","x"],"y",1)',
        'P["run_table"](m,[["x","y"],[1,2]],["x","z"],"y",1)',
        'P["run_table"](m,[["x","y"]],["x","y"],"y",1)',
        'P["run_table"](m,[["x","y"],[1,2]],[],"y",1)',
        'P["run_table"](m,[["x"," "],[1,2]],["x"," "],"y",1)',
    ])

    fixed = load_fixture(model(node("Identity", ["x"], "y"),
                               [port("x", 2, (2, 2))], [port("y", 2, (2, 2))]))
    run(fixed + 'print(P["run_matrix"](m,[[1,2],[3,255],[4,5],[6,7]],"y",2))',
        ["[[1, 2], [3, 255], [4, 5], [6, 7]]"])
    reject(fixed, ['P["run_matrix"](m,[[1,2],[3,4],[5,6]],"y",2)',
                   'P["run_matrix"](m,[[1,2],[3,4]],"y",1)',
                   'P["run_matrix"](m,[[1,2],[3,256]],"y",2)',
                   'P["run_matrix"](m,[[1,2],[3,0.5]],"y",2)'])

    labels = load_fixture(model(node("ArgMax", ["x"], "y", axis=1, keepdims=0),
                                [port("x")], [port("y", 7, ("N",))]))
    run(labels + 'print(P["run_matrix"](m,[[1,2],[5,4],[1,1]],"y",2))', ["[[1], [0], [0]]"])
    wrong_rows = load_fixture(model(node("Concat", ["x", "x"], "y", axis=0),
                                    [port("x")], [port("y", 1, ("M", 2))]))
    run(wrong_rows + 'print(is_null(P["run_matrix"](m,[[1,2]],"y",1)))\nprint(P["last_error"]())',
        ["真", "出力の型・次元数・行数が一致しません"])
    varying = load_fixture(model(node("NonZero", ["x"], "y"),
                                 [port("x")], [port("y", 7, (2, "K"))]))
    run(varying + 'print(is_null(P["run_matrix"](m,[[1,0],[0,0],[1,1],[0,0]],"y",2)))\nprint(P["last_error"]())',
        ["真", "バッチ間で出力列数が変化しました"])
    for dtype, dims in [(8, ("N", 2)), (9, ("N", 2)), (1, ("N", 1, 2)), (1, ("N", "N"))]:
        unsupported = load_fixture(model(node("Identity", ["x"], "y"),
                                         [port("x", dtype, dims)], [port("y", dtype, dims)]))
        reject(unsupported, ['P["run_matrix"](m,[[1,2]],"y",1)'])

    annotated = model(node("Identity", ["x"], "y"), [port("x")], [port("y")], "恒等写像")
    annotated += field(2, "Hajimu") + field(4, "jp.example") + field(5, 9007199254740993)
    annotated += field(6, "検証用")
    for key, value in [("種類", "分類"), ("z", "末尾"), ("a", ""), ("version", "custom")]:
        annotated += field(14, field(1, key) + field(2, value))
    annotated_path = folder / "注釈.onnx"
    annotated_path.write_bytes(annotated)
    settings = '[[intra_threads, 2], [optimization, basic], [cpu_arena, 偽], [memory_pattern, 真]]'
    metadata = ('[[producer_name, Hajimu], [graph_name, test], [domain, jp.example], '
                '[version, 9007199254740993], [description, 検証用], [graph_description, 恒等写像]]')
    custom = "[[a, ], [version, custom], [z, 末尾], [種類, 分類]]"
    run(start + f"""
print(P["session_options"](m))
print(P["追加情報"](m))
print(P["モデル情報"](m)[1])
var opts=[["memory_pattern",true],["optimization","basic"],["cpu_arena",false],["intra_threads",2]]
var f=P["指定モデル読込"]("{annotated_path.as_posix()}",opts)
print(P["モデル情報"](f))
print(P["custom_metadata"](f))
print(P["セッション設定"](f))
var b=P["load_bytes_with"]({list(annotated)},P["session_options"](f))
print(P["close"](f))
print(P["session_options"](b))
print(P["model_metadata"](b))
print(P["追加情報"](b))
print(P["run"](b,[["x",[1,2],[3,4]]])[0][3])
print(P["session_options"](m))
print(P["close"](b))
print(P["close"](m))
""", ["[[intra_threads, 1]]", "[]", "[graph_name, test]", metadata, custom, settings,
      "真", settings, metadata, custom, "[3, 4]", "[[intra_threads, 1]]", "真", "真"])

    run(f"""
var b=P["指定バイト読込"]({list(pair)},[["memory_pattern",false],["cpu_arena",true]])
print(P["session_options"](b))
print(P["close"](b))
var m=P["load_model_with"]("examples/pair.onnx",[])
print(P["session_options"](m))
print(P["close"](m))
""", ["[[intra_threads, 1], [cpu_arena, 真], [memory_pattern, 偽]]", "真", "[[intra_threads, 1]]", "真"])
    for level in ["disable", "basic", "extended", "all"]:
        run(f"""
var m=P["load_model_with"]("examples/pair.onnx",[["optimization","{level}"]])
print(P["session_options"](m)[1][1])
print(P["run_selected"](m,[["x",[1,2],[2,3]],["y",[1,2],[4,5]]],["product"])[0][3])
print(P["close"](m))
""", [level, "[8, 15]", "真"])

    bad_settings = ["null", "[1]", '[["optimization"]]', '[["optimization", "auto"]]',
                    '[["optimization", ""]]', '[["optimization", 1]]', '[["intra_threads", 0]]',
                    '[["intra_threads", 65]]', '[["intra_threads", 1.5]]', '[["cpu_arena", 1]]',
                    '[["memory_pattern", "true"]]', '[["cpu_arena", true], ["cpu_arena", false]]',
                    '[["unknown", 1]]', '[[1, true]]']
    run(start + "".join(f'print(is_null(P["load_model_with"]("examples/pair.onnx",{v})))\n'
                        for v in bad_settings) + f"""
print(is_null(P["指定バイト読込"]({list(pair)},[["intra_threads",false]])))
print(P["last_error"]()!="")
print(P["session_options"](m))
print(P["last_error"]()=="")
print(P["close"](m))
print(is_null(P["model_metadata"](m)))
print(is_null(P["custom_metadata"](m)))
print(is_null(P["session_options"](m)))
print(P["last_error"]())
""", ["真"] * len(bad_settings) + ["真", "真", "[[intra_threads, 1]]", "真", "真",
                                 "真", "真", "真", "無効なハンドルです"])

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
    run(f'var m=P["load_model"]("{div.as_posix()}")\n' + """
print(is_null(P["run_batch"](m,[["x",[[1,2],[3,4]]],["y",[[1,1],[0,2]]]],"z",1)))
print(P["last_error"]())
print(P["run_batch"](m,[["x",[[1,2]]],["y",[[2,2]]]],"z",1))
print(P["last_error"]()=="")
""", ["真", "非有限の出力です", "[[0.5, 1]]", "真"])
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

print(f"PASS: {checks} checks, quickstart, advanced, workflow, batches, tables, score alignment, labels, multi-I/O, "
      "model/custom metadata, CPU settings, validation, vectors, errors, lifecycle, 14 scalar types")
