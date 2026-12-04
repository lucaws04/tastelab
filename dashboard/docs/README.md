# TasteLab Dashboard: documentation

This folder holds the documentation of the TasteLab Dashboard.

```
docs/
├── researcher_manual.md              # Manual for researchers
├── Technical_report_dashboard.pdf    # Technical report
└── README.md                         # This overview
```

## Manual for researchers

[`researcher_manual.md`](researcher_manual.md) is written for students and researchers. It explains how to get to the dashboard, how the data sync worked, how to read the speech and tracking results, and how to label participants with the annotation tool.

## Technical report

[`Technical_report_dashboard.pdf`](Technical_report_dashboard.pdf) is written for developers, system administrators and assessors. It covers:

- the architecture: the Flask backend, the PostgreSQL schema and the MinIO connection;
- the ETL logic: the "sync and store" approach and the bulk import of data;
- how the NLP and computer vision results end up in the dashboard;
- planned improvements, such as user roles and real-time data import.

## Quick reference

During the project, the dashboard ran on internal BUas servers. You had to be on the campus network (Eduroam) or connected through the BUas VPN. New results came in through the Sync Data button in the experiment overview, or automatically every 24 hours.

This portfolio copy runs locally and has no sync module. See the [dashboard README](../README.md) to start it with demo data.

## Related documentation

- [Dashboard README](../README.md): installation and local development.
- The ETL sync module (`sync/`) is not part of this portfolio copy, because it depended on the private BUas MinIO server.

Contact: the dashboard was developed by Ayumi K. For questions about this portfolio copy, open an issue in the GitHub repository.

Last updated: December 2026

Developed by: Ayumi K.
