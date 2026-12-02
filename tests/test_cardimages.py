from cubebot.cardimages import index_cards


def _u(x):
    return {"image_uris": {"normal": x, "small": x, "large": x}}


def test_face_name_does_not_shadow_real_card():
    cards = [
        {"name": "Emeritus of Ideation // Ancestral Recall", "layout": "prepare",
         "card_faces": [{"name": "Emeritus of Ideation", **_u("emeritus")}, {"name": "Ancestral Recall"}]},
        {"name": "Ancestral Recall", **_u("ancestral")},
    ]
    idx = index_cards(cards)
    assert idx["ancestral recall"]["normal"] == "ancestral"
    assert idx["emeritus of ideation"]["normal"] == "emeritus"
