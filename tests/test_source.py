import json
from pathlib import Path

import cv2
import jsonschema
import numpy as np
from aiohttp.test_utils import AioHTTPTestCase

from football_source.worker import ORIGIN, create_app


def packet(session, seq=1, *, epoch=0, fixture=True, calibrate=False, cut=False):
    metadata = {
        "session_id": session, "epoch": epoch, "seq": seq,
        "time_basis": "media", "source_time_us": seq * 100_000,
        "width": 720, "height": 320, "fixture": fixture, "calibrate": calibrate,
    }
    image = np.zeros((320, 720, 3), dtype=np.uint8)
    if not cut:
        for x in (60, 660):
            for y in (12, 308):
                cv2.rectangle(image, (x-5, y-5), (x+5, y+5), (255, 255, 255), -1)
    cv2.circle(image, (180, 120), 8, (255, 255, 0), -1)
    return json.dumps(metadata).encode() + b"\n" + cv2.imencode(".jpg", image)[1].tobytes()


class WorkerTest(AioHTTPTestCase):
    async def get_application(self):
        return create_app()

    async def connect(self):
        ws = await self.client.ws_connect("/frames", origin=ORIGIN)
        session = (await ws.receive_json())["session_id"]
        return ws, session

    async def test_fixture_requires_calibration_and_clears_on_cut(self):
        ws, session = await self.connect()
        schema = json.loads(Path("schemas/football_overlay.v1.json").read_text())
        for seq, reason in enumerate(["uncalibrated", None, "landmarks_lost", "uncalibrated"], 1):
            await ws.send_bytes(packet(session, seq, calibrate=seq == 2, cut=seq == 3))
            result = await ws.receive_json()
            jsonschema.validate(result, schema)
            self.assertEqual(result["source_time_us"], seq * 100_000)
            self.assertEqual(result["reason"], reason)
            if reason:
                self.assertEqual(result["players"], [])
            else:
                player, = result["players"]
                self.assertAlmostEqual(player["x_m"], 30 * 0.9144, delta=0.2)
                self.assertAlmostEqual(player["y_m"], 20 * 0.9144, delta=0.2)
        await ws.close()

    async def test_epoch_reset_and_untracked_real_video(self):
        ws, session = await self.connect()
        await ws.send_bytes(packet(session, calibrate=True))
        self.assertTrue((await ws.receive_json())["valid"])
        await ws.send_bytes(packet(session, 2, epoch=1))
        self.assertEqual((await ws.receive_json())["reason"], "uncalibrated")
        await ws.send_bytes(packet(session, 3, epoch=2, fixture=False, calibrate=True))
        result = await ws.receive_json()
        self.assertEqual(result["reason"], "tracker_unavailable")
        self.assertEqual(result["players"], [])
        await ws.close()

    async def test_origin_session_and_sequence(self):
        response = await self.client.get("/frames", headers={"Origin": "https://example.org"})
        self.assertEqual(response.status, 403)
        ws, session = await self.connect()
        await ws.send_bytes(packet("not-this-session"))
        await ws.receive()
        self.assertEqual(ws.close_code, 1008)
        ws, session = await self.connect()
        await ws.send_bytes(packet(session))
        await ws.receive_json()
        await ws.send_bytes(packet(session))
        await ws.receive()
        self.assertEqual(ws.close_code, 1008)

    async def test_demo_pages_and_example(self):
        for path, text in [("/", "Mark snap"), ("/live", 'id="game"')]:
            response = await self.client.get(path)
            self.assertIn(text, await response.text())
        jsonschema.validate(
            json.loads(Path("examples/football_overlay.json").read_text()),
            json.loads(Path("schemas/football_overlay.v1.json").read_text()),
        )

    async def test_reconnect_and_late_epoch(self):
        ws, session = await self.connect()
        await ws.send_bytes(packet(session, epoch=1, calibrate=True))
        self.assertTrue((await ws.receive_json())["valid"])
        await ws.send_bytes(packet(session, 2, epoch=0))
        await ws.receive()
        self.assertEqual(ws.close_code, 1008)
        ws, fresh = await self.connect()
        self.assertNotEqual(fresh, session)
        await ws.send_bytes(packet(fresh))
        self.assertEqual((await ws.receive_json())["reason"], "uncalibrated")
        await ws.close()
