import numpy as np
import pytest

from pukapuka_az import core


def random_positions(cols, rows, n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        p = core.Position.initial(cols, rows)
        for _ in range(int(rng.integers(0, 40))):
            mv = p.legal_moves()
            if not mv:
                break
            if p.play(mv[int(rng.integers(len(mv)))]) != 0:
                break
            out.append(p.copy())
    return out[:n]


@pytest.mark.parametrize("cols,rows", [(4, 3), (4, 4)])
def test_action_roundtrip(cols, rows):
    A = core.num_actions(cols, rows)
    for p in random_positions(cols, rows, 300):
        mask = core.legal_mask(p)
        idx = set()
        for m in p.legal_moves():
            a = core.action_index(p, m)
            assert 0 <= a < A
            assert core.action_to_move(p, a) == m
            idx.add(a)
        assert idx == set(np.nonzero(mask)[0].tolist())
        assert len(idx) == len(p.legal_moves())


@pytest.mark.parametrize("cols,rows", [(4, 3), (4, 4)])
def test_mirror_symmetry(cols, rows):
    perm = core.mirror_permutation(cols, rows)
    assert sorted(perm.tolist()) == list(range(core.num_actions(cols, rows)))
    for p in random_positions(cols, rows, 300, seed=1):
        pm = p.mirrored()
        assert np.array_equal(core.encode(pm), core.encode(p)[:, ::-1, :])
        mirrored_actions = {core.action_index(pm, m) for m in pm.legal_moves()}
        assert mirrored_actions == {int(perm[core.action_index(p, m)]) for m in p.legal_moves()}


def test_rotation_invariance_of_encoding():
    for p in random_positions(4, 4, 200, seed=2):
        assert np.array_equal(core.encode(p), core.encode(p.rotated()))


def test_mcts_finds_immediate_win():
    # SELF leader can capture the OPP leader at once
    p = core.Position.from_string("4x3 ..../.Ll./.... - S")
    cfg = core.MctsConfig()
    cfg.simulations = 50
    cfg.add_noise = False
    b = core.BatchMcts(4, 3, 1, cfg, 1)
    b.set_root(0, p)
    A = b.num_actions
    feats = np.zeros((1, core.NUM_PLANES, 3, 4), np.float32)
    ids = np.zeros(1, np.int32)
    sides = np.zeros(1, np.int32)
    while not b.analysis_done():
        n = b.gather(feats, ids, sides)
        if n == 0:
            break
        b.scatter(np.zeros((n, A), np.float32), np.zeros(n, np.float32), n)
    st = b.root_stats(0)
    best = st["moves"][int(np.argmax(st["visits"]))]
    assert p.move_to_string(best) == "2b3b"


def test_searcher_finds_win():
    p = core.Position.from_string("4x3 ..../.Ll./.... - S")
    r = core.Searcher(8).search(p, time_ms=100)
    assert r["lines"][0]["mate"] and r["lines"][0]["score"] > 0
