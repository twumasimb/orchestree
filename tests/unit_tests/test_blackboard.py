import pytest

from orchestree.blackboard import Blackboard


def test_blackboard_set_and_get():
    bb = Blackboard()
    bb.set("key1", "value1")
    assert bb.get("key1") == "value1"


def test_blackboard_get_nonexistent_key():
    bb = Blackboard()
    with pytest.raises(KeyError):
        bb.get("nonexistent")


def test_blackboard_has():
    bb = Blackboard()
    bb.set("key1", "value1")
    assert bb.has("key1")
    assert not bb.has("key2")


def test_blackboard_keys():
    bb = Blackboard()
    bb.set("key1", "value1")
    bb.set("key2", "value2")
    assert set(bb.keys()) == {"key1", "key2"}


def test_blackboard_to_dict():
    bb = Blackboard()
    bb.set("key1", "value1")
    bb.set("key2", "value2")
    data = bb.to_dict()
    assert data == {"key1": "value1", "key2": "value2"}


def test_blackboard_metadata():
    bb = Blackboard()
    bb.set("key1", "value1", source="test_source")
    assert bb.has("key1")
    assert "key1" in bb._metadata
    assert bb._metadata["key1"]["source"] == "test_source"


def test_nested_paths_preserve_exact_keys_and_null_values():
    bb = Blackboard()
    bb.set('evidence', {'matches':[{'score':0.8}], 'missing':None})
    assert bb.get('evidence.matches.0.score') == 0.8
    assert bb.has('evidence.missing')
    assert bb.get('evidence.missing') is None
    assert not bb.has('evidence.matches.1')
    bb.set('evidence.matches.0.score',0.9)
    assert bb.get('evidence.matches.0.score') == 0.9
    assert bb.get('evidence')['matches'][0]['score'] == 0.8
