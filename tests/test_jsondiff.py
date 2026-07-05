from pdrift.jsondiff import Change, diff_json, is_long_string_change


def test_no_changes():
    doc = {"a": 1, "b": {"c": [1, 2]}}
    assert diff_json(doc, dict(doc)) == []


def test_added_removed_changed_dotted_paths():
    old = {"user": {"email": "a@x.com", "address": {"city": "Berlin"}}, "plan": "pro"}
    new = {"user": {"address": {"city": "Munich"}, "phone": "123"}, "plan": "pro"}
    changes = {(c.kind, c.path) for c in diff_json(old, new)}
    assert ("removed", "user.email") in changes
    assert ("added", "user.phone") in changes
    assert ("changed", "user.address.city") in changes
    assert len(changes) == 3


def test_primitive_list_reorder_is_no_change():
    # issue #6: reordered primitive lists compare as multisets
    assert diff_json({"topics": ["a", "b", "c"]}, {"topics": ["c", "a", "b"]}) == []
    assert diff_json(["x", 1, None], [None, "x", 1]) == []


def test_primitive_list_reorder_plus_swap_is_one_change():
    changes = diff_json({"topics": ["a", "b", "c"]}, {"topics": ["c", "d", "a"]})
    assert len(changes) == 1
    ch = changes[0]
    assert (ch.kind, ch.path, ch.old, ch.new) == ("changed", "topics[]", "b", "d")


def test_primitive_list_added_removed():
    changes = diff_json({"tags": ["a", "b"]}, {"tags": ["b", "a", "c"]})
    assert [(c.kind, c.path, c.new) for c in changes] == [("added", "tags[]", "c")]

    changes = diff_json({"tags": ["a", "b"]}, {"tags": ["a"]})
    assert [(c.kind, c.path, c.old) for c in changes] == [("removed", "tags[]", "b")]


def test_primitive_list_duplicates_counted():
    changes = diff_json({"t": ["a", "a", "b"]}, {"t": ["a", "b", "b"]})
    assert len(changes) == 1  # one "a" became one "b"


def test_multiset_distinguishes_types():
    # True != 1 and 1 != "1" in the multiset keying
    assert len(diff_json({"t": [1]}, {"t": [True]})) == 1
    assert len(diff_json({"t": [1]}, {"t": ["1"]})) == 1


def test_object_lists_stay_positional():
    old = {"items": [{"n": 1}, {"n": 2}]}
    new = {"items": [{"n": 2}, {"n": 1}]}
    paths = {(c.kind, c.path) for c in diff_json(old, new)}
    assert ("changed", "items[0].n") in paths
    assert ("changed", "items[1].n") in paths


def test_type_change_is_changed():
    changes = diff_json({"v": 1}, {"v": "1"})
    assert [(c.kind, c.path) for c in changes] == [("changed", "v")]


def test_root_scalar_change():
    changes = diff_json("yes", "no")
    assert [(c.kind, c.path) for c in changes] == [("changed", "(root)")]


def test_is_long_string_change():
    long = "x" * 41
    assert is_long_string_change(Change("changed", "p", old=long, new="short"))
    assert not is_long_string_change(Change("changed", "p", old="short", new="tiny"))
    assert not is_long_string_change(Change("changed", "p", old=long, new=123))
    assert not is_long_string_change(Change("removed", "p", old=long))
