"""Line map between two versions of script.py: old line number -> new line number for every unchanged line."""
import difflib
import pathlib

R1 = pathlib.Path(__file__).resolve().parents[2]
OLD = R1 / "v7_clean" / "script.py"
NEW = R1 / "dino_vi" / "script.py"


def line_map(old=OLD, new=NEW):
    a = open(old, encoding="utf-8").read().splitlines()
    b = open(new, encoding="utf-8").read().splitlines()
    m = {}
    for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            m[blk.a + k + 1] = blk.b + k + 1
    return m


def func_keys(src):
    """{key: (first line, last line)} for every def in source order. A name already used by an earlier def gets
    '<enclosing def>.<name>' (DINO-VIII has two nested 'area' / 'contain'), so each function has its own key."""
    import ast
    out = {}

    def visit(node, parent):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.FunctionDef):
                key = ch.name if ch.name not in out else f"{parent}.{ch.name}"
                assert key not in out, key
                out[key] = (ch.lineno, ch.end_lineno)
                visit(ch, ch.name)
            else:
                visit(ch, parent)

    visit(ast.parse(src), None)
    return out
