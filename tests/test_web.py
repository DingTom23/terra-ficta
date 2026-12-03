"""The viewer links geographic places to the same pixels as the PNG."""

from atlas.gazetteer import Entry
from atlas.labels import Label
from atlas.web import place_index, viewer_html


def test_an_unprinted_place_can_be_found_on_the_framed_map():
    province = Label("HAWLAND", 30, 15, "region", 20, prov=2)
    town = Label("Littlewick", 10, 20, "town", 10, prov=2, drawn=False)
    places = place_index(7, (40, 50), (120, 100), (10, 10, 110, 90),
                         [province, town], [Entry("Littlewick", "town", "A hamlet.")])
    hamlet = next(place for place in places if place["kind"] == "town")
    assert (hamlet["x"], hamlet["y"]) == (10, 20)
    assert (hamlet["u"], hamlet["v"]) == (0.25, 0.5)
    assert hamlet["entry"] == "A hamlet." and hamlet["province"] == "Hawland"
    assert hamlet["printed"] is False


def test_a_title_is_embedded_as_data():
    page = viewer_html([{"title": "</script>"}])
    assert page.count("</script>") == 1
    assert r"\u003c/script>" in page
