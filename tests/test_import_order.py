"""The modules that make facts import one another in one order, by public names only."""

import ast
import importlib
import pathlib

import pytest

import deity_informant_evidence

#: Each module after every one it imports.
ORDER = (
    "cost",
    "native",
    "layout",
    "components",
    "facts",
    "statefacts",
    "compose",
    "trace",
    "provenance",
    "observe",
    "answers",
    "planned",
    "banked",
    "runfacts",
    "synthconstant",
    "synthmemo",
    "synthcopies",
    "synthdomain",
    "synthjoin",
    "synthexplain",
    "synthresult",
    "bankpredicate",
    "banksynth",
    "synth",
    "factsources",
)


def imported(tree):
    """``(node, module, name, local name)`` of each name ``tree`` imports from the package,
    ``name`` None for a module itself."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        module = (
            f"deity_informant_evidence.{node.module or ''}".rstrip(".")
            if node.level
            else node.module
        )
        for a in node.names:
            if module == "deity_informant_evidence":
                yield node, a.name, None, a.asname or a.name
            elif module.startswith("deity_informant_evidence."):
                yield node, module.split(".")[1], a.name, a.asname or a.name


@pytest.mark.parametrize("name", ORDER)
def test_a_facts_module_imports_only_public_names_of_those_before_it(name):
    path = pathlib.Path(deity_informant_evidence.__file__).with_name(f"{name}.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    before, modules = ORDER[: ORDER.index(name)], {}
    for node, module, item, local in imported(tree):
        assert node in tree.body, f"line {node.lineno} imports {module} inside a function"
        if module in ORDER:
            assert module in before, f"line {node.lineno} imports {module}, no earlier module"
            assert item is None or not item.startswith("_"), f"line {node.lineno}: {item}"
            if item is None:
                modules[local] = module
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            private = node.attr.startswith("_") and node.value.id in modules
            assert not private, f"line {node.lineno}: {node.value.id}.{node.attr}"
    assert importlib.import_module(f"deity_informant_evidence.{name}").__doc__
