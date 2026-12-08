import pytest

from orchestree.tool import Tool, tool


def test_tool_decorator_basic():
    @tool(description="Adds two numbers")
    def add(a: int, b: int) -> int:
        return a + b

    assert isinstance(add, Tool)
    assert add.name == "add"
    assert add.description == "Adds two numbers"
    assert callable(add)


def test_tool_decorator_execution():
    @tool(description="Multiplies two numbers")
    def multiply(x: int, y: int) -> int:
        return x * y

    result = multiply(x=3, y=4)
    assert result == 12


def test_tool_decorator_signature():
    @tool(description="Test function")
    def test_func(a: int, b: str, c: float) -> str:
        return f"{a} {b} {c}"

    assert "a" in test_func.signature
    assert "b" in test_func.signature
    assert "c" in test_func.signature
    assert test_func.signature["a"] == int
    assert test_func.signature["b"] == str
    assert test_func.signature["c"] == float


def test_tool_decorator_empty_description():
    with pytest.raises(ValueError, match="description cannot be empty"):
        @tool(description="")
        def invalid_func():
            pass


def test_tool_decorator_whitespace_description():
    with pytest.raises(ValueError, match="description cannot be empty"):
        @tool(description="   ")
        def invalid_func():
            pass
