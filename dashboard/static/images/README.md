# TasteLab Dashboard - Images Directory

This directory contains visual assets for the TasteLab Dashboard application.

## Directory Structure

```
images/
├── buas.gif           # BUas logo (navigation bar and favicon)
├── 404.jpg            # 404 Page Not Found error page
└── 500.jpg            # 500 Internal Server Error page
```

## Images

### Logo (`buas.gif`)
- **Usage:** Navigation bar branding and browser tab icon (`base.html`)
- **Usage in templates:**
```html
<img src="{{ url_for('static', filename='images/buas.gif') }}"
     alt="Logo"
     width="40" height="40">
```

### Error Pages

**404 Error (`404.jpg`)**
- **Purpose:** Display on HTTP 404 Page Not Found errors
- **Template:** `404.html`
- **Usage in templates:**
```html
<img src="{{ url_for('static', filename='images/404.jpg') }}"
     alt="404 - page not found">
```

**500 Error (`500.jpg`)**
- **Purpose:** Display on HTTP 500 Internal Server Error
- **Template:** `500.html`
- **Usage in templates:**
```html
<img src="{{ url_for('static', filename='images/500.jpg') }}"
     alt="500 - internal server error">
```

## Adding New Images

1. Optimize image file (compress, resize as needed)
2. Add to this directory
3. Use appropriate Flask URL helper:
```python
url_for('static', filename='images/filename.png')
```
4. Update this README

## Naming Convention

- Use lowercase with hyphens: `buas.gif`, `404.jpg`
- Be descriptive: `500.jpg` not `error5.jpg`
- No spaces in filenames

---

**Last Updated:** December 2026
**Maintained by:** Ayumi K.
