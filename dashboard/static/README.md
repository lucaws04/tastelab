# TasteLab Dashboard: static files

This folder holds the stylesheets and images of the dashboard. Flask serves these files directly and the browser caches them.

```
static/
├── css/          # Stylesheets (11 files)
└── images/       # Images (3 files)
```

## css/

`base.css` has the global styles that every page uses. Each page also has its own stylesheet. [`css/README.md`](css/README.md) describes them all.

## images/

- `buas.gif`: the BUas logo in the navigation bar and the browser tab
- `404.jpg`: the image on the 404 page
- `500.jpg`: the image on the 500 page

[`images/README.md`](images/README.md) has the details.

## Using static files in templates

Generate the URLs with Flask's `url_for()`:

```jinja
<!-- CSS -->
<link rel="stylesheet" href="{{ url_for('static', filename='css/base.css') }}">
<link rel="stylesheet" href="{{ url_for('static', filename='css/experiments.css') }}">

<!-- Images -->
<img src="{{ url_for('static', filename='images/buas.gif') }}" alt="Logo">
```

## Naming

- CSS files use kebab-case, for example `single-experiment.css` or `speech-to-text.css`.
- Image names are lowercase with hyphens, for example `buas.gif`, `404.jpg` and `500.jpg`.

## Adding files

1. Put the file in `css/` or `images/`.
2. Follow the naming rules above.
3. Compress images and keep CSS small before you add them.
4. Update the README in that folder.
5. Link the file in the templates with `url_for()`.

## Security

- Never put credentials or API keys in static files.
- Validate and clean any file that users upload.
- Use HTTPS in production.

---

Last updated: December 2026

Developed by: Ayumi K.
