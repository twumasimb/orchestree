import pytest

from orchestree.planning.validator import validate_bt_structure


def test_validate_valid_action():
    bt_json = {
        "type": "ACTION",
        "tool": "some_tool"
    }
    assert validate_bt_structure(bt_json) is True


def test_validate_valid_sequence():
    bt_json = {
        "type": "SEQUENCE",
        "children": [
            {"type": "ACTION", "tool": "tool1"},
            {"type": "ACTION", "tool": "tool2"}
        ]
    }
    assert validate_bt_structure(bt_json) is True


def test_validate_missing_type():
    bt_json = {"tool": "some_tool"}
    with pytest.raises(ValueError, match="missing 'type' field"):
        validate_bt_structure(bt_json)


def test_validate_control_node_missing_children():
    bt_json = {
        "type": "SEQUENCE"
    }
    with pytest.raises(ValueError, match="must have 'children' field"):
        validate_bt_structure(bt_json)


def test_validate_control_node_empty_children():
    bt_json = {
        "type": "SEQUENCE",
        "children": []
    }
    with pytest.raises(ValueError, match="must have at least one child"):
        validate_bt_structure(bt_json)


def test_validate_action_missing_tool():
    bt_json = {
        "type": "ACTION"
    }
    with pytest.raises(ValueError, match="must have 'tool' field"):
        validate_bt_structure(bt_json)


def test_validate_unknown_node_type():
    bt_json = {
        "type": "INVALID_TYPE"
    }
    with pytest.raises(ValueError, match="Unknown node type"):
        validate_bt_structure(bt_json)


def test_validate_nested_structure():
    bt_json = {
        "type": "SEQUENCE",
        "children": [
            {"type": "ACTION", "tool": "tool1"},
            {
                "type": "SELECTOR",
                "children": [
                    {"type": "ACTION", "tool": "tool2"}
                ]
            }
        ]
    }
    assert validate_bt_structure(bt_json) is True


def test_validate_not_dict():
    with pytest.raises(ValueError, match="must be a dictionary"):
        validate_bt_structure("not a dict")
