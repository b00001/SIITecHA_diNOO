"""Line map between two versions of script.py: old line number -> new line number for every unchanged line."""
import difflib
OLD = "/home/user/siteckm/round1/v7_clean/script.py"
NEW = "/home/user/siteckm/round1/dino_vi/script.py"


def line_map(old=OLD, new=NEW):
    a, b = open(old).read().splitlines(), open(new).read().splitlines()
    m = {}
    for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            m[blk.a + k + 1] = blk.b + k + 1
    return m
