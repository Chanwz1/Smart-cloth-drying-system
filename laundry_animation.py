"""Mount a single clothesline scene and send it the latest recommendation."""

import streamlit as st

from config import ROOT

ASSETS = ROOT / "assets"
MESSAGES = {
    "waiting": "Find a good time to dry your clothes.",
    "outside_safe": "Low rainfall risk. Clothes can remain outside.",
    "warning_transition": "High rainfall risk. Bring the clothes indoors.",
    "currently_raining": "It is currently raining. Avoid outdoor drying.",
    "unavailable": "Laundry recommendation unavailable",
}

_scene = st.components.v2.component(
    "clothesline_scene",
    html=(
        '<section class="laundry-hero" data-weather="dry" data-stage="outdoors">'
        '<div class="laundry-copy" role="status" aria-live="polite" aria-atomic="true">'
        '<p>Laundry recommendation</p><h2></h2></div>'
        f'{(ASSETS / "laundry-scene.svg").read_text(encoding="utf-8")}</section>'
    ),
    css=(ASSETS / "laundry.css").read_text(encoding="utf-8"),
    js=(ASSETS / "laundry.js").read_text(encoding="utf-8"),
)


def show_recommendation(state: str, *, key: str = "laundry-recommendation") -> None:
    _scene(key=key, data={"state": state, "message": MESSAGES[state]})
