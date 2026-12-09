"""Mount a single clothesline scene and send it the latest recommendation."""

from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

from config import ROOT, TIMEZONE

ASSETS = ROOT / "assets"
PERIOD_STARTS = ((20, "night"), (18, "evening"), (12, "afternoon"), (6, "morning"), (0, "night"))
MESSAGES = {
    "waiting": "Enter weather readings to get a laundry recommendation.",
    "outside_safe": "Low rainfall risk. Clothes can remain outside.",
    "warning_transition": "High rainfall risk. Bring the clothes indoors.",
    "currently_raining": "It is currently raining. Avoid outdoor drying.",
    "entered_rain": "Rain in the entered conditions. Avoid outdoor drying.",
    "unavailable": "Laundry recommendation unavailable",
}

_scene = st.components.v2.component(
    "clothesline_scene",
    html=(
        '<section class="laundry-hero" data-weather="dry" data-stage="outdoors">'
        '<div class="laundry-copy" role="status" aria-live="polite" aria-atomic="true">'
        '<p>Laundry recommendation</p><h2></h2><p class="laundry-context"></p></div>'
        f'{(ASSETS / "laundry-scene.svg").read_text(encoding="utf-8")}</section>'
    ),
    css=(ASSETS / "laundry.css").read_text(encoding="utf-8"),
    js=(ASSETS / "laundry.js").read_text(encoding="utf-8"),
)


def time_of_day(timestamp: datetime) -> str:
    hour = timestamp.astimezone(ZoneInfo(TIMEZONE)).hour
    return next(period for start, period in PERIOD_STARTS if hour >= start)


def show_recommendation(state: str, timestamp: datetime, *, live: bool = False,
                        text: tuple[str, str] | None = None) -> None:
    data = {
        "state": state, "message": MESSAGES[state], "period": time_of_day(timestamp),
    }
    if text is not None:
        data.update(message=text[0], description=text[1])
    if live:
        data.update(timezone=TIMEZONE, periodStarts=PERIOD_STARTS)
    _scene(key="laundry-recommendation", data=data)
