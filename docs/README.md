# Documentation

This directory contains the project's reports, research documents, visuals and conventions.

## Folder Structure

- [`reports/`](reports/): research proposal, pitch, technical and final reports, ethics and legal compliance, and a data quality audit
- [`visuals/`](visuals/): flowchart and lab floor plan
- [`references.md`](references.md): research papers the team used
- [`standard.md`](standard.md): naming conventions and folder structure

## reports/

| File | Content | Author |
|---|---|---|
| [`Research_Proposal.pdf`](reports/Research_Proposal.pdf) | Objectives and methodology of the TasteLab project | TasteLab team |
| [`Pitch.pdf`](reports/Pitch.pdf) | Project overview and value proposition | TasteLab team |
| [`Ethics_and_legal_compliance.pdf`](reports/Ethics_and_legal_compliance.pdf) | GDPR (AVG) compliance, privacy by design, DPIA summary and bias assessment | Lucas Duckworth |
| [`Backend - Technical Report.pdf`](reports/Backend%20-%20Technical%20Report.pdf) | Technical report on the Dagster backend pipeline | Yash Yadav |
| [`final_report.pdf`](reports/final_report.pdf) | Final report covering all components | TasteLab team |
| [`DATA_QUALITY_REPORTING.ipynb`](reports/DATA_QUALITY_REPORTING.ipynb) | Data quality audit of the speech-to-text outputs | Jeremy van Gorp |

The technical report of the dashboard is in [`dashboard/docs/`](../dashboard/docs/), and the model evaluation report of the computer vision part is in [`computer_vision/Iterations/`](../computer_vision/Iterations/).

## visuals/

- [`flowchart tastelab.png`](visuals/flowchart%20tastelab.png) and [`Flowchart-TasteLab-Blauw.pdf`](visuals/Flowchart-TasteLab-Blauw.pdf): the data flow from video input to the dashboard
- [`lab_floor_plan.png`](visuals/lab_floor_plan.png): the TasteLab room with the camera positions

## How to Use

- Read [`Ethics_and_legal_compliance.pdf`](reports/Ethics_and_legal_compliance.pdf) before changing anything about person tracking or re-identification, so the changes stay within the legal and ethical boundaries.
- Follow [`standard.md`](standard.md) for file, folder and code naming.
