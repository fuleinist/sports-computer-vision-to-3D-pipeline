import test from "node:test";
import assert from "node:assert/strict";
import { Sampler, cropRect, selectVideo, shareTab } from "../football_source/web/source.mjs";

function harness() {
  const sent = [];
  const source = new Sampler("session", "media", (meta, pixels) => sent.push({ ...meta, pixels }));
  const frame = (time, geometry = "720x320") =>
    source.sample(time, geometry, time / 1000, () => time);
  return { source, sent, frame };
}

test("10 Hz, latest two pending, one in flight, source time and browser latency", () => {
  const { source, sent, frame } = harness();
  for (let t = 0; t <= 600_000; t += 50_000) frame(t);
  assert.equal(source.sampled, 7);
  assert.equal(source.dropped, 4);
  assert.equal(sent.length, 1);
  assert.equal(source.accept(sent[0], 612), 612);
  assert.equal(sent[1].pixels, 500_000);
  assert.equal(sent[1].source_time_us, 500_000);
  assert.equal(source.accept(sent[1], 640), 140);
  assert.equal(sent[2].pixels, 600_000);
});

test("old results cannot survive seek, stall, crop, regression, reconnect or stop", () => {
  const { source, sent, frame } = harness();
  frame(300_000);
  frame(400_000);
  frame(50_000);
  frame(160_000, "cropped");
  source.reset();
  frame(180_000);
  assert.deepEqual(sent.map(x => x.epoch), [0, 1, 2, 3]);
  for (const result of sent.slice(0, 3)) assert.equal(source.accept(result, 500), null);
  assert.equal(source.accept({ ...sent[3], session_id: "other" }, 500), null);
  source.close();
  source.close();
  frame(300_000);
  assert.equal(source.accept(sent[3], 500), null);
  assert.equal(sent.length, 4);
});

test("capture rejects missing and ambiguous elements and invalid crops", () => {
  const doc = { querySelectorAll: () => [] };
  assert.throws(() => selectVideo(doc, "#game"), /missing/i);
  doc.querySelectorAll = () => [{ tagName: "VIDEO" }, { tagName: "VIDEO" }];
  assert.throws(() => selectVideo(doc, "video"), /ambiguous/i);
  doc.querySelectorAll = () => [{ tagName: "DIV" }];
  assert.throws(() => selectVideo(doc, "#game"), /video/i);
  assert.throws(() => cropRect([0, 0, 0, 20], 100, 100));
  assert.throws(() => cropRect([1, 0, 100, 20], 100, 100));
  assert.deepEqual(cropRect([10, 0, 40, 20], 100, 100), [10, 0, 40, 20]);
});

test("tab capture is video only and stops rejected surfaces", async () => {
  await assert.rejects(shareTab(async () => { throw new Error("denied"); }), /denied/);
  let stopped = false;
  const track = { getSettings: () => ({ displaySurface: "window" }), stop: () => stopped = true };
  const stream = { getTracks: () => [track], getVideoTracks: () => [track] };
  await assert.rejects(shareTab(async options => {
    assert.equal(options.audio, false);
    return stream;
  }), /tab/i);
  assert.ok(stopped);
});
