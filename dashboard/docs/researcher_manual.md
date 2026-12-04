# TasteLab Dashboard: manual for researchers

The TasteLab Dashboard shows the results of an experiment (video and audio) in a form you can use without a background in data science.

## Contents

1. [Access](#access)
2. [Data synchronization](#data-synchronization)
3. [Speech and emotion analysis](#speech-and-emotion-analysis)
4. [Participant tracking and movement](#participant-tracking-and-movement)
5. [Human-in-the-loop annotation](#human-in-the-loop-annotation)
6. [Reading the results carefully](#reading-the-results-carefully)

## Access

During the project the dashboard ran on a BUas server that was not reachable from the internet. You had to be on the campus network (Eduroam or the faculty Wi-Fi) or connected through the BUas VPN (FortiClient), with BUas set as the active gateway.

This portfolio copy runs on your own computer instead. The [dashboard README](../README.md) explains how to start it.

## Data synchronization

In the original setup, an ETL module fetched new results from the MinIO storage server every 24 hours. When you had just finished an experiment, you could press the Sync Data button at the top of the experiment overview to fetch the results straight away.

The ETL module is not part of this portfolio copy, because it depended on the private BUas MinIO server. The Sync Data button therefore shows an error. To see example data, run `python seed_demo_data.py` in the dashboard folder.

## Speech and emotion analysis

The pipeline transcribes the audio and analyses the text. The dashboard shows the results:

- an AI summary of what was discussed;
- an emotion label for every transcript segment, and a chart of how often each emotion occurs;
- moments where several emotions were detected at the same time (for example happy and hopeful);
- action items and the questions people asked, each question with a confidence score;
- the full transcript with timestamps.

## Participant tracking and movement

The computer vision model follows participants through the room with four cameras. The dashboard shows:

- a heatmap of the four camera zones, from green (least time) to red (most time);
- a table with the share of time spent in each camera view;
- a card for every participant with the number of cameras that saw them and their total time;
- a timeline slider that replays where each participant was.

## Human-in-the-loop annotation

The re-identification model learns from labels that researchers give. Labeling needs a MinIO server with labeling jobs that the pipeline created.

1. Open a job on the Manual Annotation page and enter the number of participants.
2. For each group of person crops, choose the right person (Person 1, Person 2 and so on). Use Mark Staff for people who are not participants.
3. Use Undo to fix a wrong label and Skip to leave out crops of poor quality.
4. When a job is finished, the labeled crops are copied to MinIO. The pipeline then trains the model on them, so it can recognise those participants in the rest of the video.

## Reading the results carefully

- The questions come with a confidence score. Check low scores yourself.
- Audio and video are separate streams, so they can be slightly out of sync. Check important moments against the timestamped transcript.

## Need help?

If something doesn't work, open an issue in the GitHub repository. The [technical report](Technical_report_dashboard.pdf) explains how the dashboard was built.

---

Last updated: December 2026

Developed by: Ayumi K.
