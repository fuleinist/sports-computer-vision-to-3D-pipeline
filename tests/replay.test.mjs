import test from "node:test";
import assert from "node:assert/strict";
import {Play} from "../football_source/web/replay.mjs";

const first = {session_id:"demo", epoch:0, shot:1, source_time_us:200_000};

test("scrub by source time and show gaps instead of inventing positions", () => {
  const play = new Play();
  play.start(first, 35);
  const second = {...first, source_time_us:800_000};
  play.append(second);
  assert.equal(play.line, 35);
  assert.equal(play.duration, 600_000);
  assert.equal(play.at(10_000), first);
  assert.equal(play.at(400_000), null);
  assert.equal(play.at(600_000), second);
});

test("only one short shot from one session and epoch can enter a play", () => {
  for (const change of [{epoch:1}, {shot:2}, {session_id:"new"}, {source_time_us:31_000_000}]) {
    const play = new Play();
    play.start(first, null);
    play.append({...first, source_time_us:300_000, ...change});
    assert.equal(play.recording, false);
    assert.deepEqual(play.records, [first]);
  }
});
