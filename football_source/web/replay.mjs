// One short, manually anchored window. A discontinuity ends the window.
export class Play {
  records = [];
  recording = false;
  line = null;

  start(record, line) {
    this.records = [record];
    this.line = line;
    this.recording = true;
  }

  append(record) {
    if (!this.recording) return;
    const first = this.records[0];
    if (record.session_id !== first.session_id || record.epoch !== first.epoch ||
        record.shot !== first.shot || record.source_time_us - first.source_time_us > 30_000_000) {
      this.recording = false;
      return;
    }
    this.records.push(record);
  }

  get duration() {
    return this.records.at(-1).source_time_us - this.records[0].source_time_us;
  }

  at(offset) {
    const time = this.records[0].source_time_us + offset;
    for (let i = this.records.length - 1; i >= 0; --i) {
      const record = this.records[i];
      if (record.source_time_us <= time) {
        return time - record.source_time_us <= 200_000 ? record : null;
      }
    }
    return null;
  }
}

export function draw(canvas, field, record, line) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!field) return;
  const {length_yd: length, width_yd: width, end_zone_yd: end,
    hash_yards_from_sideline: hash, yard_line_spacing_yd: spacing} = field;
  ctx.save();
  ctx.translate(0, canvas.height);
  ctx.scale(canvas.width / length, -canvas.height / width);
  ctx.fillStyle = "#206241";
  ctx.fillRect(end, 0, length - 2 * end, width);
  ctx.fillStyle = "#8bb69e";
  for (let x = end; x <= length - end; x++) {
    if (x % spacing === 0) ctx.fillRect(x, 0, .18, width);
    for (const y of [hash, width - hash]) ctx.fillRect(x, y - .3, .2, .6);
  }
  if (line !== null) {
    ctx.fillStyle = "#ffd365";
    ctx.fillRect(line, 0, .45, width);
  }
  ctx.fillStyle = "cyan";
  for (const p of record?.players ?? []) {
    ctx.beginPath();
    ctx.arc(p.x_m / .9144, p.y_m / .9144, 1.2, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.restore();
}
