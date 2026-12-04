# Reports

This directory contains the reports, research proposal and compliance documentation of the TasteLab project.

## Files

- [`Research_Proposal.pdf`](Research_Proposal.pdf): the research questions and methodology, including how the pipeline processes the camera streams to track person movement and sentiment.
- [`Pitch.pdf`](Pitch.pdf): a high-level overview used to communicate the project goals to stakeholders.
- [`Ethics_and_legal_compliance.pdf`](Ethics_and_legal_compliance.pdf) (Lucas Duckworth): the legal basis for processing under the GDPR (AVG), data minimisation and storage limits, privacy by design (camera positioning, re-identification without biometrics, anonymous speaker diarization, on-premise storage), a DPIA summary and a bias assessment.
- [`Backend - Technical Report.pdf`](Backend%20-%20Technical%20Report.pdf) (Yash Yadav): the Dagster backend pipeline, its stages, technology stack and design principles.
- [`final_report.pdf`](final_report.pdf): the technical development of all components: backend pipeline, computer vision, speech-to-text and dashboard.
- [`DATA_QUALITY_REPORTING.ipynb`](DATA_QUALITY_REPORTING.ipynb): a notebook that audits the quality of the speech-to-text outputs (transcripts, timestamps, speaker labels, emotions and summaries).

## How to Use

- Refer to [`Ethics_and_legal_compliance.pdf`](Ethics_and_legal_compliance.pdf) before implementing new tracking features, to make sure they meet the defined privacy standards.
- Use [`DATA_QUALITY_REPORTING.ipynb`](DATA_QUALITY_REPORTING.ipynb) to audit the outputs of the speech-to-text pipeline.
