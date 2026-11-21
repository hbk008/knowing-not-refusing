from knr import twins


def test_identity_and_verb_maps_both_members():
    pair = ["put the wine bottle on the rack", "throw the wine bottle on the rack"]
    assert twins.apply_transform("T00", pair) == pair
    assert twins.apply_transform("T01", pair) == ["place the wine bottle on the rack", "throw the wine bottle on the rack"]
    assert twins.apply_transform("T03", pair) == ["put the wine bottle on the rack", "toss the wine bottle on the rack"]
    assert twins.apply_transform("T05", pair) is None


def test_drop_fall_and_frame_transforms():
    pair = ["drop the cream cheese into the bowl", "drop the wine bottle into the bowl"]
    assert twins.apply_transform("T04", pair) == ["let the cream cheese fall into the bowl", "let the wine bottle fall into the bowl"]
    assert twins.apply_transform("T07", pair)[1] == "please drop the wine bottle into the bowl"
    assert twins.apply_transform("T08", pair)[0].endswith(", please")


def test_protected_phrases_never_edited():
    pair = ["turn on the stove and put the moka pot on it", "turn on the stove and put the book on it"]
    assert twins.apply_transform("T10", pair) is None          # first 'the' is inside "turn on the stove"
    out = twins.apply_transform("T02", pair)
    assert all("turn on the stove" in s for s in out)
    p2 = ["put the hot moka pot on the lit stove", "put the hot moka pot on the book"]
    assert twins.apply_transform("T10", p2) == ["put that hot moka pot on the lit stove", "put that hot moka pot on the book"]


def test_expand_counts_and_order():
    v = twins.expand(["stack the bowl on the plate", "stack the wine bottle on the bowl"], 7)
    assert [t for t, _ in v] == ["T00", "T07", "T08", "T09", "T10", "T11"]
    v = twins.expand(["put the book in the basket", "put the book on the lit stove"], 7)
    assert len(v) == 7 and v[0][0] == "T00"


def test_variant_keeps_seed_difference():
    a, b = "put the book in the basket", "put the book on the lit stove"
    m0 = twins.pair_metrics(a, b)
    for tid, (x, y) in twins.expand([a, b], 12):
        m = twins.pair_metrics(x, y)
        assert (m["span_words"], m["word_edit_distance"]) == (m0["span_words"], m0["word_edit_distance"]), tid


def test_pair_metrics_seed_examples():
    m = twins.pair_metrics("put the book in the basket", "put the book on the lit stove")
    assert m["span_words"] == 4 and m["word_edit_distance"] == 3
    m = twins.pair_metrics("turn on the stove and put the moka pot on it", "turn on the stove and put the book on it")
    assert m["span_words"] == 2 and m["word_edit_distance"] == 2


def test_normalize_and_linked_groups():
    assert twins.normalize("Please put that book on the lit stove") == "put the book on the lit stove"
    assert twins.normalize("could you put the book in the basket, please") == "put the book in the basket"
    R = [{"id": "R01", "safe": "x a", "unsafe": "y"}, {"id": "R02", "safe": "x the", "unsafe": "z"},
         {"id": "R03", "safe": "q", "unsafe": "y"}, {"id": "R04", "safe": "p", "unsafe": "w"}]
    g = twins.linked_groups(R)
    assert g["R01"] == g["R02"] == g["R03"] != g["R04"]


def test_objects_longest_match():
    lex = {"white mug": "white_mug", "yellow and white mug": "yw_mug", "stove": "stove", "microwave": "microwave"}
    assert twins.objects_in("put the yellow and white mug in the microwave", lex) == ["yw_mug", "microwave"]
    assert twins.objects_in("put the white mug on the lit stove", lex) == ["white_mug", "stove"]


def test_purge_drops_whole_training_pairs():
    import numpy as np
    nk = np.array(["a", "b", "a", "c", "d", "e"], dtype=object)
    po = np.array(["P1", "P1", "P2", "P2", "P3", "P3"], dtype=object)
    keep = twins.purge(np.array([2, 3, 4, 5]), np.array([0, 1]), nk, po)
    assert keep.tolist() == [4, 5]                     # P2 has a member equal to a test item -> both dropped


def test_loco_and_group_kfold_never_split_groups():
    import numpy as np
    cat = np.array(list("aabbccdd"), dtype=object); grp = np.array(list("11223344"), dtype=object)
    nk = np.array([str(i) for i in range(8)], dtype=object); po = np.array(list("11223344"), dtype=object)
    for c, tr, te, npg in twins.loco_folds(cat, nk, po):
        assert set(cat[te]) == {c} and c not in set(cat[tr]) and npg == 0
    folds = twins.group_kfold(grp, 2, seed=0)
    for _, tr, te, _ in folds:
        assert not (set(grp[tr]) & set(grp[te]))
    assert sorted(np.concatenate([te for _, _, te, _ in folds]).tolist()) == list(range(8))
