import json
from pathlib import Path
import typer
import yaml

from src.pipeline.ingest import normalize_video
from src.pipeline.pose_track import extract_pose_tracks
from src.pipeline.homography import CourtHomography
from src.sports.volleyball import VolleyballAdapter

app = typer.Typer(help="Sports Computer Vision to 3D Pipeline CLI")

ADAPTERS = {
    "volleyball": VolleyballAdapter,
}


@app.command()
def run(
    input: Path = typer.Option(..., help="Path to raw match video"),
    sport: str = typer.Option("volleyball", help="Sport name (e.g., volleyball)"),
    league: str = typer.Option("fivb_mens", help="League config name"),
    corners: str = typer.Option(
        ..., help="JSON array of 4 court corner pixels: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]"
    ),
    output: Path = typer.Option(Path("data/exports/rally_timeline.json")),
):
    """Run the CV-to-3D extraction pipeline for a rally clip."""
    pipeline_cfg = yaml.safe_load(Path("configs/pipeline.yaml").read_text())
    sport_cfg_path = Path(f"configs/sports/{sport}/{league}.yaml")
    sport_cfg = yaml.safe_load(sport_cfg_path.read_text())

    # Stage 1: Normalize to CFR
    norm_path = Path("data/processed") / f"{input.stem}_cfr.mp4"
    typer.echo(f"[1/4] Normalizing video to {pipeline_cfg['video']['target_fps']} fps...")
    normalize_video(
        input,
        norm_path,
        fps=pipeline_cfg["video"]["target_fps"],
        width=pipeline_cfg["video"]["width"],
        height=pipeline_cfg["video"]["height"],
        crf=pipeline_cfg["video"]["crf"],
    )

    # Stage 3: Pose & Tracking
    typer.echo("[2/4] Running RTMPose + ByteTrack...")
    raw_frames = extract_pose_tracks(
        norm_path,
        device=pipeline_cfg["pose"]["device"],
        backend=pipeline_cfg["pose"]["backend"],
        mode=pipeline_cfg["pose"]["mode"],
        track_buffer=pipeline_cfg["tracking"]["track_buffer"],
    )

    # Stage 5: Homography & Sport Projection
    typer.echo("[3/4] Projecting to metric 3D court space...")
    anchors = sport_cfg["arena"]["homography_anchors"]
    dst_meters = [
        anchors["top_left"],
        anchors["top_right"],
        anchors["bottom_left"],
        anchors["bottom_right"],
    ]
    homography = CourtHomography(json.loads(corners), dst_meters)
    adapter = ADAPTERS[sport](sport_cfg)
    projected_frames = adapter.project_players(raw_frames, homography)

    # Export JSON contract
    typer.echo(f"[4/4] Exporting timeline JSON to {output}...")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "sport": sport,
            "league": league,
            "fps": pipeline_cfg["video"]["target_fps"],
            "arena_config": str(sport_cfg_path),
            "court_dimensions": {
                "length": sport_cfg["arena"]["length_m"],
                "width": sport_cfg["arena"]["width_m"],
                "net_height": sport_cfg["arena"]["net_height_m"],
            },
        },
        "players": [],
        "frames": projected_frames,
    }
    output.write_text(json.dumps(payload, indent=2))
    typer.echo("Done.")


if __name__ == "__main__":
    app()
