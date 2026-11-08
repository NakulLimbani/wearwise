import pytest

from wearwise_core.taxonomy import GarmentClass, load_garment_taxonomy, normalize_source_name


def test_loads_and_matches_enum():
    t = load_garment_taxonomy("garment-v1")
    assert t.keys() == [g.value for g in GarmentClass]
    assert [c.index for c in t.classes] == list(range(8))


def test_source_name_lookup_is_case_and_space_insensitive():
    t = load_garment_taxonomy()
    assert t.class_for_source_name("Shirt,  Blouse").key == "tops"
    assert t.class_for_source_name("vest").key == "outerwear"
    assert t.class_for_source_name("shoe") is None
    assert t.class_for_source_name("sleeve") is None


def test_unknown_version():
    with pytest.raises(ValueError):
        load_garment_taxonomy("nope")


def test_normalize():
    assert normalize_source_name("  Top,  T-Shirt ") == "top, t-shirt"