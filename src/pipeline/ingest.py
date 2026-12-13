from pathlib import Path
import ffmpeg


def normalize_video(
    input_path: Path,
    output_path: Path,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
    crf: int = 18,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> Path:
    """Normalize raw match footage to constant framerate (CFR) H.264."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_kwargs = {}
    if start_sec is not None:
        input_kwargs["ss"] = start_sec
    if end_sec is not None:
        input_kwargs["to"] = end_sec

    (
        ffmpeg.input(str(input_path), **input_kwargs)
        .filter("fps", fps=fps)
        .filter("scale", width, height)
        .output(
            str(output_path),
            vcodec="libx264",
            crf=crf,
            vsync="cfr",
            an=None,
        )
        .overwrite_output()
        .run(quiet=True)
    )
    return output_path
