# TasteLab Dashboard - Static Directory

This directory contains all static assets for the TasteLab Dashboard, including stylesheets and images. Static files are served directly by Flask and cached by the browser.

## Directory Structure

```
static/
├── css/          # Stylesheets (11 files)
└── images/       # Images and visual assets (3 files)
```

## Subdirectories

### `css/`
Contains organized stylesheets for the application:
- **base.css** - Global styles used across all pages
- **Page-specific CSS** - Dedicated styles for each feature

**See:** [`css/README.md`](css/README.md) for detailed documentation

### `images/`
Stores application visual assets:
- **buas.gif** - BUas logo (navigation bar and favicon)
- **404.jpg** - 404 error page
- **500.jpg** - 500 error page

**See:** [`images/README.md`](images/README.md) for detailed documentation

## Using Static Files in Templates

Use Flask's `url_for()` function to generate URLs:

```jinja
<!-- CSS -->
<link rel="stylesheet" href="{{ url_for('static', filename='css/base.css') }}">
<link rel="stylesheet" href="{{ url_for('static', filename='css/experiments.css') }}">

<!-- Images -->
<img src="{{ url_for('static', filename='images/buas.gif') }}" alt="Logo">
```

## Naming Conventions

- **CSS files:** `kebab-case.css` (e.g., `single-experiment.css`, `speech-to-text.css`)
- **Images:** `lowercase-with-hyphens` (e.g., `buas.gif`, `404.jpg`, `500.jpg`)

## Adding New Assets

1. Place in appropriate subdirectory (`css/` or `images/`)
2. Follow naming conventions
3. Optimize before adding (compress images, minify CSS)
4. Update relevant README file
5. Link in Flask templates using `url_for()`

## Security

- Never store sensitive data (credentials, API keys) in static files
- Validate and sanitize any user uploads
- Use HTTPS in production

---

**Last Updated:** December 2026

**Maintained by:** Ayumi K.
