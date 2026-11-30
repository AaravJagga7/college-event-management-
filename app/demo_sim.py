"""
/demo: an interactive SIMULATOR for presentations. Everything on the page is generated in the browser.

It calls no model and reads no project data. Teacher names are placeholders. The "SIMULATED" label is part of the
page and of every chart title, so numbers cannot be mistaken for model results.
"""

import os

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_sim.html")
router = APIRouter(tags=["Simulator"])


@router.get("/demo", response_class=HTMLResponse)
def simulator() -> HTMLResponse:
    with open(PAGE, encoding="utf-8") as f:
        return HTMLResponse(f.read())
