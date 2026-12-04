# TasteLab Video Session Organizer (CLI)

A command-line tool that turns a folder of raw TasteLab camera recordings into organised sessions. I built it as a standalone CLI first; the same logic was later integrated into the Dagster pipeline as [`VideoProcessor`](../../pipeline/tastelab_dagster_v5_nemo.py#L181-L369).

**Author:** Lucas Duckworth

## What it does

The cameras in the TasteLab name their recordings `<experiment>-<camera>-video<N>-<YYYYMMDDHHMM>.mp4`. The CLI:

1. reads the experiment name, camera, video number and start time from each file name;
2. groups all recordings with the same start time into one session;
3. moves them to `sessions/<YYYY-MM-DD>/session_<HHMM>_<experiment>/` with consistent names (`<camera>_video<N>.mp4`);
4. writes a `metadata.json` for every session;
5. remembers the processed files in `.tastelab/processed.json`, so a second run only handles new recordings.

Optionally it first downloads new recordings from MinIO and afterwards uploads the sorted sessions (with rclone and a remote called `tastelab`).

**Before:**
```
video_folder/
├── Prototype 3-3x PTZ Cameras-video3-202405081501.mp4
├── Prototype 3-Portable Cameras-video1-202405081501.mp4
├── Prototyping 1-3x PTZ Cameras-video1-202405081131.mp4
└── ... (hundreds of unorganised videos)
```

**After:**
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

```bash
cd deployment/cli
pip install -r requirements.txt
```

## Try it with the test batch

[`test_videos_batch/`](test_videos_batch/) contains 20 empty `.mp4` files with TasteLab-style file names and no video content, so you can try the tool without real recordings. `process` moves files, so copy the folder to a scratch location first:

```bash
cp -r deployment/cli/test_videos_batch /tmp/tastelab-test     # Windows: xcopy /E /I deployment\cli\test_videos_batch %TEMP%\tastelab-test
cd /tmp/tastelab-test                                         # Windows: cd %TEMP%\tastelab-test
python <path-to-repo>/deployment/cli/tastelab_cli.py init
python <path-to-repo>/deployment/cli/tastelab_cli.py process --dry-run                   # preview only
python <path-to-repo>/deployment/cli/tastelab_cli.py process --no-download --no-upload   # organise locally, without MinIO
python <path-to-repo>/deployment/cli/tastelab_cli.py status
python <path-to-repo>/deployment/cli/tastelab_cli.py export
```

The result is four sessions (Experiment A, Taste Test B, Coffee Testing and Single Test), each with its renamed videos and a `metadata.json`.

## Commands

| Command | What it does |
|---|---|
| `init [--input DIR] [--output DIR]` | Creates the `.tastelab/` configuration (in the input folder and in your home folder) and the output folder (default: `<input>/sessions`) |
| `process [--input DIR] [--output DIR] [--dry-run]` | Organises the videos into sessions |
| `process --download/--no-download [--bucket NAME]` | Downloads new videos from MinIO before processing (default: on, bucket `tastelab-videos/`) |
| `process --upload/--no-upload [--upload-bucket NAME]` | Uploads the sorted sessions to MinIO afterwards (default: on, bucket `tastelab-videos-sorted/`) |
| `status [--input DIR]` | Shows how many videos have been processed and how many are still waiting |
| `export [--output DIR]` | Collects all `metadata.json` files into `dashboard_export.json` |

## Notes

- `process` **moves** the files into the session folders. Run it with `--dry-run` first.
- The MinIO download and upload need rclone with a remote called `tastelab` (see [`config/rclone.conf.example`](../../config/rclone.conf.example)). Without rclone, use `--no-download --no-upload`.
- Delete `.tastelab/processed.json` to process the same files again.

## License

MIT, see [LICENSE](LICENSE).
