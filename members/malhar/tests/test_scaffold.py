import sys


def test_package_imports_without_model_dependencies():
    import wearwise_malhar

    assert wearwise_malhar.__version__
    assert "ultralytics" not in sys.modules and "torch" not in sys.modules