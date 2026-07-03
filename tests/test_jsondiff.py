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


def test_list_diffs_by_index():
    changes = diff_json({"tags": ["a", "b"]}, {"tags": ["a", "c", "d"]})
    kinds = {(c.kind, c.path) for c in changes}
    assert ("changed", "tags[1]") in kinds
    assert ("added", "tags[2]") in kinds

    changes = diff_json({"tags": ["a", "b"]}, {"tags": ["a"]})
    assert {(c.kind, c.path) for c in changes} == {("removed", "tags[1]")}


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
