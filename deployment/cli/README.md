# TasteLab video session organizer (CLI)

A command-line tool that turns a folder of raw TasteLab camera recordings into organised sessions. I built it as a standalone tool first. The Dagster pipeline later got an extended version of the same idea, [`VideoProcessor`](../../pipeline/tastelab_dagster_v5_nemo.py#L181-L369), which also skips certain camera streams, stores video durations and names the session folders `<experiment>_<HHMM>`.

Author: Lucas Duckworth

## What it does

The cameras in the TasteLab name their recordings `<experiment>-<camera>-video<N>-<YYYYMMDDHHMM>.mp4`. The tool:

1. reads the experiment name, camera, video number and start time from each file name;
2. puts all recordings with the same start time in one session;
3. moves them to `sessions/<YYYY-MM-DD>/session_<HHMM>_<experiment>/` and renames them to `<camera>_video<N>.mp4`;
4. writes a `metadata.json` for every session;
5. keeps a list of processed files in `.tastelab/processed.json`, so a second run only handles new recordings.

By default `process` also downloads new recordings from MinIO first and uploads the sorted sessions afterwards. That part uses rclone with a remote called `tastelab`.

Before:
```
video_folder/
├── Prototype 3-3x PTZ Cameras-video3-202405081501.mp4
├── Prototype 3-Portable Cameras-video1-202405081501.mp4
├── Prototyping 1-3x PTZ Cameras-video1-202405081131.mp4
└── ... (hundreds of unsorted videos)
```

After:
```
sessions/
├── 2024-05-08/
│   ├── session_1501_Prototype_3/
│   │   ├── 3x_ptz_cameras_video3.mp4
│   │   ├── portable_cameras_video1.mp4
│   │   └── metadata.json
│   └── session_1131_Prototyping_1/
│       ├── 3x_ptz_cameras_video1.mp4
│       └── metadata.json
└── dashboard_export.json
```

## Installation

From the repository root:

```bash
pip install -r deployment/cli/requirements.txt
```

## Try it with the test batch

[`test_videos_batch/`](test_videos_batch/) holds 20 empty `.mp4` files with TasteLab-style names, so you can try the tool without real recordings. `process` moves files, so work on a copy. Run these commands from the repository root.

PowerShell (Windows):

```powershell
Copy-Item -Recurse deployment\cli\test_videos_batch "$env:TEMP\tastelab-test"
$cli = (Resolve-Path deployment\cli\tastelab_cli.py).Path
Set-Location "$env:TEMP\tastelab-test"
python $cli init
python $cli process --dry-run
python $cli process --no-download --no-upload
python $cli status
python $cli export
```

macOS or Linux:

```bash
cp -r deployment/cli/test_videos_batch /tmp/tastelab-test
CLI="$PWD/deployment/cli/tastelab_cli.py"
cd /tmp/tastelab-test
python "$CLI" init
python "$CLI" process --dry-run
python "$CLI" process --no-download --no-upload
python "$CLI" status
python "$CLI" export
```

The result is four sessions (Experiment A, Taste Test B, Coffee Testing and Single Test). Each has its renamed videos and a `metadata.json`, and `export` writes `sessions/dashboard_export.json`.

## Commands

| Command | What it does |
|---|---|
| `init [--input DIR] [--output DIR]` | Creates the `.tastelab/` configuration in the input folder and in your home folder, plus the output folder (default: `<input>/sessions`) |
| `process [--input DIR] [--output DIR] [--dry-run]` | Sorts the videos into sessions. Without `--input` it uses the folder from your last `init` |
| `process --download/--no-download [--bucket NAME]` | Downloads new videos from MinIO first (default: on, bucket `tastelab-videos/`) |
| `process --upload/--no-upload [--upload-bucket NAME]` | Uploads the sorted sessions afterwards (default: on, bucket `tastelab-videos-sorted/`) |
| `status [--input DIR]` | Shows how many videos are processed and how many are still waiting (default: current folder) |
| `export [--output DIR]` | Collects all `metadata.json` files into `dashboard_export.json` (default: `./sessions`) |

## Notes

- `process` moves the files into the session folders, so run it with `--dry-run` first.
- The MinIO download and upload need rclone with a remote called `tastelab` (see [`config/rclone.conf.example`](../../config/rclone.conf.example)). If rclone is missing, the tool says so and you can use `--no-download --no-upload` instead.
- To process files again, put them back in the input folder and delete `.tastelab/processed.json`.

## License

MIT, see [LICENSE](LICENSE).
