# Reports

This folder holds the reports, the research proposal and the compliance documentation of the TasteLab project.

- [`Research_Proposal.pdf`](Research_Proposal.pdf): the research questions and the method, including how the pipeline would process the camera streams to track movement and sentiment.
- [`Pitch.pdf`](Pitch.pdf): the project overview the team used to explain its goals to stakeholders.
- [`Ethics_and_legal_compliance.pdf`](Ethics_and_legal_compliance.pdf) by Lucas Duckworth: the legal basis for processing under the GDPR (AVG), data minimisation and storage limits, privacy by design (camera positioning, re-identification without biometrics, anonymous speaker diarization, on-premise storage), a DPIA summary and a bias assessment.
- [`Backend - Technical Report.pdf`](Backend%20-%20Technical%20Report.pdf) by Yash Yadav: the Dagster backend pipeline, its stages, its technology stack and its design principles.
- [`final_report.pdf`](final_report.pdf): how each component was built: backend pipeline, computer vision, speech-to-text and dashboard.
- [`DATA_QUALITY_REPORTING.ipynb`](DATA_QUALITY_REPORTING.ipynb): a notebook that checks the quality of the speech-to-text output (transcripts, timestamps, speaker labels, emotions and summaries).

## How to use

- Check new tracking features against [`Ethics_and_legal_compliance.pdf`](Ethics_and_legal_compliance.pdf) before you build them.
- Use [`DATA_QUALITY_REPORTING.ipynb`](DATA_QUALITY_REPORTING.ipynb) to audit the output of the speech-to-text pipeline.
