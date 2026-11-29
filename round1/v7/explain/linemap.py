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
