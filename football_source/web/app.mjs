import {Sampler, cropRect, selectVideo, shareTab} from "./source.mjs";
import {Play, draw} from "./replay.mjs";

const $ = id => document.getElementById(id);
function button(id) {
  const element = $(id);
  if (!(element instanceof HTMLButtonElement)) throw Error(`Missing button ${id}`);
  return element;
}
function input(id) {
  const element = $(id);
  if (!(element instanceof HTMLInputElement)) throw Error(`Missing input ${id}`);
  return element;
}
const mode = document.querySelector("select");
const page = document.querySelector("iframe");
const preview = document.querySelector("video");
function canvasById(id) {
  const element = $(id);
  if (!(element instanceof HTMLCanvasElement)) throw Error(`Missing canvas ${id}`);
  return element;
}
const cropped = canvasById("cropped");
const overhead = canvasById("field");
const scrub = input("scrub");
const play = new Play();
let current, field, latest, replaying = false, animation;

mode.onchange = () => {
  $("pageConfig").hidden = mode.value !== "Live page";
  $("fileConfig").hidden = mode.value !== "File";
};

function render(record) {
  const line = replaying || play.recording ? play.line : input("line").valueAsNumber;
  draw(overhead, field, record, Number.isFinite(line) ? line : null);
  const label = record ? `${(record.source_time_us / 1e6).toFixed(2)} s · ${
    record.reason ?? `calibrated r${record.calibration_revision}`}` : "Gap · no positions";
  $("overlay").textContent = `${replaying ? "Replay" : play.recording ? "Recording" : "Live"} · ${label} · unlinked`;
}

function controls() {
  button("snap").disabled = !latest || play.recording || replaying;
  button("end").disabled = !play.recording;
  button("replay").disabled = scrub.disabled = play.recording || play.records.length < 2;
  button("back").disabled = !replaying;
  if (play.records.length) scrub.max = String(play.duration);
}

function live() {
  cancelAnimationFrame(animation);
  replaying = false;
  render(latest);
  controls();
}

button("snap").onclick = () => {
  if (!input("line").reportValidity()) return;
  play.start(latest, input("line").valueAsNumber);
  controls();
};
button("end").onclick = () => {
  play.recording = false;
  live();
};
button("back").onclick = live;
function seek(us) {
  replaying = true;
  scrub.value = String(us);
  render(play.at(us));
  controls();
}
scrub.oninput = () => {
  cancelAnimationFrame(animation);
  seek(scrub.valueAsNumber);
};
button("replay").onclick = () => {
  cancelAnimationFrame(animation);
  const start = performance.now();
  function tick() {
    const us = Math.min(play.duration, (performance.now() - start) * 1000);
    seek(us);
    if (us < play.duration) animation = requestAnimationFrame(tick);
  }
  tick();
};

function gap(message) {
  $("status").textContent = message;
  latest = null;
  play.recording = false;
  if (!replaying) render(null);
  controls();
}

function disconnect(run, message) {
  run.sampler?.close();
  run.socket?.close();
  run.video?.cancelVideoFrameCallback?.(run.callback);
  clearInterval(run.timer);
  run.video?.removeEventListener("seeking", run.seek);
  run.socket = null;
  button("calibrate").onclick = null;
  button("calibrate").disabled = true;
  gap(message);
}

function stop(message = "Stopped") {
  const run = current;
  current = null;
  if (run) {
    disconnect(run, message);
    run.stream?.getTracks().forEach(track => track.stop());
    if (run.file) URL.revokeObjectURL(run.file);
  }
  page.onload = null;
  page.src = "about:blank";
  button("confirm").onclick = input("rect").oninput = null;
  cropped.width = 0;
  input("rect").value = "";
  preview.srcObject = null;
  preview.removeAttribute("src");
  preview.load();
  page.hidden = preview.hidden = $("crop").hidden = true;
  button("start").disabled = button("share").disabled = mode.disabled = false;
  button("stop").disabled = true;
  $("stats").textContent = "";
  play.records = [];
  live();
}

function connect(run, video, fixture, crop = null) {
  if (current !== run) return;
  run.video = video;
  if (!video.requestVideoFrameCallback) throw Error("Video frame capture unsupported");
  const basis = crop ? "capture" : "media";
  const socket = run.socket = new WebSocket(`ws://${location.host}/frames`);
  const connected = () => current === run && run.socket === socket;
  const fail = message => {
    if (connected()) disconnect(run, message);
  };
  socket.onclose = () => fail("Worker unavailable · playback independent · Stop then Start to reconnect");
  $("status").textContent = "Connecting";
  let calibrate = false, lastFrame = performance.now(), latency = 0, waiting = false;
  let sampler, firstTime, lastResult = 0;
  button("calibrate").onclick = () => { calibrate = true; };

  function send(meta, canvas) {
    const header = {...meta, fixture, calibrate, width:canvas.width, height:canvas.height};
    calibrate = false;
    canvas.toBlob(blob => {
      if (!connected() || meta.epoch !== sampler.epoch) return;
      if (!blob || socket.readyState !== WebSocket.OPEN) return fail("Cannot send video pixels");
      socket.send(new Blob([JSON.stringify(header) + "\n", blob]));
    }, "image/jpeg", .9);
  }

  function frame(_videoNow, info) {
    if (!connected()) return;
    // The iframe's callback clock can have a different time origin.
    const now = performance.now();
    try {
      const w = video.videoWidth, h = video.videoHeight;
      if (crop && (w !== run.width || h !== run.height)) return stop("Tab resized · confirm crop again");
      const [x, y, width, height] = crop ?? [0, 0, w, h];
      const scale = Math.min(1, 1280 / width, 720 / height);
      if (crop && info.mediaTime < firstTime) {
        sampler.reset();
        gap("Capture clock changed");
        firstTime = info.mediaTime;
      }
      firstTime ??= info.mediaTime;
      const time = Math.round((info.mediaTime - (crop ? firstTime : 0)) * 1e6);
      if (!Number.isSafeInteger(time) || time < 0 || !width || !height) throw Error("Frame unavailable");
      const epoch = sampler.epoch;
      sampler.sample(time, `${width}x${height}`, now, () => {
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(width * scale);
        canvas.height = Math.round(height * scale);
        canvas.getContext("2d").drawImage(video, x, y, width, height, 0, 0, canvas.width, canvas.height);
        return canvas;
      });
      if (sampler.epoch !== epoch) gap("Video changed · recalibrate");
      lastFrame = now;
      waiting = false;
      run.callback = video.requestVideoFrameCallback(frame);
    } catch (error) {
      fail(`Capture unsupported: ${error.message}`);
    }
  }

  socket.onmessage = event => {
    if (!connected()) return;
    const result = JSON.parse(event.data);
    if (!sampler) {
      field = result.field;
      sampler = run.sampler = new Sampler(result.session_id, basis, send);
      sampler.epoch = run.epoch;
      button("calibrate").disabled = !fixture;
      run.seek = () => {
        sampler.reset();
        gap("Seeking · recalibrate");
      };
      video.addEventListener("seeking", run.seek);
      run.callback = video.requestVideoFrameCallback(frame);
      run.timer = setInterval(() => {
        const now = performance.now();
        const age = now - lastFrame;
        $("stats").textContent = `${basis} · age ${Math.round(age)} ms · sampled ${sampler.sampled} · dropped ${sampler.dropped} · latency ${Math.round(latency)} ms`;
        if (age > 750 && !waiting) {
          sampler.reset();
          waiting = true;
          gap(video.ended ? "Ended" : "Waiting for video");
        } else if (latest && now - lastResult > 750) {
          gap("Worker behind · waiting for results");
        }
      }, 200);
      return;
    }
    const ms = sampler.accept(result, performance.now());
    if (ms === null) return;
    latency = ms;
    if (ms > 750) return gap("Worker behind · stale result");
    lastResult = performance.now() - ms;
    $("status").textContent = `Playing · epoch ${result.epoch} · shot ${result.shot}`;
    latest = result;
    play.append(result);
    if (!replaying) render(latest);
    controls();
  };
}

let epoch = 0;
function begin() {
  button("start").disabled = button("share").disabled = mode.disabled = true;
  button("stop").disabled = false;
  $("status").textContent = "Opening source";
  current = {epoch: epoch++, width: 0, height: 0, file: "", stream: null, socket: null};
  return current;
}

button("start").onclick = async () => {
  const run = begin();
  try {
    if (mode.value === "File") {
      const file = input("file").files[0];
      if (!file) throw Error("Choose a video file");
      preview.hidden = false;
      preview.src = run.file = URL.createObjectURL(file);
      const fixture = input("synthetic").checked;
      await preview.play();
      connect(run, preview, fixture);
      return;
    }
    const fixture = mode.value === "Fixture";
    const url = new URL(fixture ? "/live" : input("url").value, location.href);
    if (url.origin !== location.origin || url.pathname === "/") {
      throw Error("Use a controlled same-origin page, or Share video tab");
    }
    const selector = fixture ? "#game" : input("selector").value;
    page.hidden = false;
    page.onload = () => {
      if (current !== run) return;
      try {
        if (run.socket) return stop("Page changed · start again");
        const doc = page.contentDocument;
        if (!doc) throw Error("Page inaccessible · use Share video tab");
        connect(run, selectVideo(doc, selector), url.pathname === "/live");
      } catch (error) { stop(error.message); }
    };
    page.src = url.href;
  } catch (error) { if (current === run) stop(error.message); }
};

button("share").onclick = async () => {
  const run = begin();
  try {
    run.stream = await shareTab(options => navigator.mediaDevices.getDisplayMedia(options));
    if (current !== run) return run.stream.getTracks().forEach(track => track.stop());
    run.stream.getVideoTracks()[0].onended = () => {
      if (current === run) stop("Tab sharing ended");
    };
    preview.hidden = false;
    preview.srcObject = run.stream;
    await preview.play();
    if (current !== run) return;
    run.width = preview.videoWidth;
    run.height = preview.videoHeight;
    $("status").textContent = `Preview only · ${run.width}×${run.height} · confirm video pixels`;
    $("crop").hidden = false;
    const rect = input("rect");
    rect.value = "";
    button("confirm").disabled = true;
    cropped.width = 0;
    rect.oninput = () => {
      try {
        const [x,y,w,h] = cropRect(rect.value.split(",").map(Number), run.width, run.height);
        cropped.width = w;
        cropped.height = h;
        cropped.getContext("2d").drawImage(preview, x, y, w, h, 0, 0, w, h);
        button("confirm").disabled = false;
      } catch {
        cropped.width = 0;
        button("confirm").disabled = true;
      }
    };
    button("confirm").onclick = () => {
      try {
        const crop = cropRect(rect.value.split(",").map(Number), run.width, run.height);
        $("crop").hidden = true;
        cropped.width = 0;
        connect(run, preview, false, crop);
      } catch (error) { stop(error.message); }
    };
  } catch (error) { if (current === run) stop(`Tab capture unavailable: ${error.message}`); }
};
button("stop").onclick = () => stop();
window.addEventListener("pagehide", () => stop());
