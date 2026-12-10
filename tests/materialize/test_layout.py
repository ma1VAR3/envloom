"""Layout helpers: class-qualified test keys for leak scans."""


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
