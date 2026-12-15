"""Loopback-only, one stateful processor per video session."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from aiohttp import WSMsgType, web

from src.sports.american_football import FIELD, AmericanFootballAdapter

ORIGIN = "http://127.0.0.1:4173"
WEB = Path(__file__).parent / "web"


def unpack(data: bytes, session: str) -> tuple[dict, bytes]:
    header, sep, jpeg = data.partition(b"\n")
    if not sep or len(header) > 2048 or not jpeg.startswith(b"\xff\xd8"):
        raise ValueError("Expected metadata and JPEG")
    meta = json.loads(header)
    if not isinstance(meta, dict) or meta.get("session_id") != session:
        raise ValueError("Wrong session")
    for key in ("seq", "epoch", "source_time_us", "width", "height"):
        if type(meta.get(key)) is not int or not 0 <= meta[key] < 2**53:
            raise ValueError(key)
    if not (0 < meta["width"] <= 1280 and 0 < meta["height"] <= 720):
        raise ValueError("Frame size")
    if meta.get("time_basis") not in ("media", "capture"):
        raise ValueError("Time basis")
    if any(type(meta.get(k)) is not bool for k in ("fixture", "calibrate")):
        raise ValueError("Frame flags")
    return meta, jpeg


async def frames(request: web.Request) -> web.WebSocketResponse:
    if request.headers.get("Origin") != ORIGIN:
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(max_msg_size=2_000_000)
    await ws.prepare(request)
    session = uuid4().hex
    await ws.send_json({"session_id": session, "field": FIELD})
    adapter = AmericanFootballAdapter()
    previous: dict = {}
    async for msg in ws:
        try:
            if msg.type != WSMsgType.BINARY:
                raise ValueError("Binary frames only")
            meta, jpeg = unpack(msg.data, session)
            if previous:
                if meta["epoch"] < previous["epoch"] or meta["seq"] <= previous["seq"]:
                    raise ValueError("Out of order")
                if meta["epoch"] == previous["epoch"]:
                    fixed = ("width", "height", "time_basis", "fixture")
                    if any(meta[k] != previous[k] for k in fixed):
                        raise ValueError("Missing discontinuity")
                    if meta["source_time_us"] <= previous["source_time_us"]:
                        raise ValueError("Time regression")
            result = await asyncio.to_thread(adapter.step, meta, jpeg)
            previous = meta
            await ws.send_json(result)
        except (ValueError, RecursionError):
            await ws.close(code=1008, message=b"Invalid frame or session")
            break
    return ws


async def page(request: web.Request) -> web.FileResponse:
    return web.FileResponse(WEB / ("live.html" if request.path == "/live" else "index.html"))


def create_app() -> web.Application:
    app = web.Application()
    app.router.add_get("/", page)
    app.router.add_get("/live", page)
    app.router.add_get("/frames", frames)
    app.router.add_static("/web/", WEB)
    return app


if __name__ == "__main__":
    web.run_app(create_app(), host="127.0.0.1", port=4173)
