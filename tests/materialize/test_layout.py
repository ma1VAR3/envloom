"""Layout helpers: class-qualified test keys for leak scans."""

from envloom.materialize.layout import with_defining_classes


def test_defined_tests_are_class_qualified_and_include_inherited() -> None:
    from envloom.materialize.layout import defined_tests

    source = (
        "class Base:\n    def test_shared(self):\n        pass\n\n"
        "class TestA(Base):\n    def test_default(self):\n        pass\n\n"
        "class TestB:\n    def test_other(self):\n        pass\n\n"
        "def test_top():\n    pass\n"
    )
    keys = defined_tests(source)
    assert ("TestA", "test_default") in keys and ("TestB", "test_default") not in keys
    assert ("TestA", "test_shared") in keys  # inherited: stripping TestA cannot remove it
    assert ("test_top",) in keys
    assert defined_tests("def broken(:\n") == set()


def test_with_defining_classes_adds_the_base_that_defines_an_inherited_test() -> None:
    source = (
        "class Mixin:\n    def test_fold(self): pass\n\n"
        "class TestA(Mixin):\n    def test_own(self): pass\n"
    )
    keys = {("TestA", "test_fold"), ("TestA", "test_own"), ("test_free",)}
    assert with_defining_classes(source, keys) == keys | {("Mixin", "test_fold")}


def test_with_defining_classes_covers_overridden_base_definitions() -> None:
    source = (
        "class TestBase:\n    def test_status(self): pass\n\n"
        "class TestPackrat(TestBase):\n    def test_status(self): pass\n"
    )
    keys = {("TestPackrat", "test_status")}
    assert with_defining_classes(source, keys) == keys | {("TestBase", "test_status")}
