# TasteLab Dashboard: CSS

This folder holds the stylesheets of the dashboard. `base.css` contains the styles that every page uses, and each page has its own stylesheet on top of that.

```
static/
├── css/
│   ├── base.css                      # Styles used on every page
│   ├── detection-tracking.css        # Participant tracking and heatmap
│   ├── doc.css                       # Privacy policy and terms of service
│   ├── experiments.css               # Experiment overview and the add-experiment form
│   ├── help.css                      # Help page
│   ├── home.css                      # Home page
│   ├── manual-annotation.css         # Manual labeling interface
│   ├── profile.css                   # Profile page
│   ├── sign-up.css                   # Login and sign-up pages
│   ├── single-experiment.css         # Experiment detail page
│   └── speech-to-text.css            # Speech-to-text page
└── images/                           # Logo and error page images
```

## base.css

`base.css` covers:

- typography: headings (h1 to h3), text hierarchy and font weights
- page layout: container, grid, sidebar and main content area
- sidebar navigation with active and hover states
- header and hero sections with a gradient background
- overview cards and general cards with hover effects
- the search bar, the navbar and dropdown menus
- buttons (primary, secondary and other variants)
- icon containers and images
- loading spinners and overlays
- empty states
- the footer
- utility classes such as highlight boxes
- the spin and pulse animations
- media queries for phones, tablets and larger screens

### Colour palette

The dashboard uses warm orange and brown colours:

```css
Primary Orange:     #ed8936
Secondary Orange:   #dd6b20
Light Orange:       #F4A261
Lighter Orange:     #F9C5A0
Text Dark:          #2d3748
Text Medium:        #718096
Text Light:         #a0aec0
Background Light:   #f8f9fa
```

The charts use these colours:

```css
Coral Red:          #f56565
Vivid Orange:       #f97316
Pumpkin Orange:     #ed8936
Peach:              #f6ad55
Pale Goldenrod:     #fbd38d
Golden Yellow:      #ecc94b
Mint Green:         #68d391
Teal:               #38b2ac
Aquamarine:         #81e6d9
Sky Blue:           #63b3ed
Cerulean Blue:      #4299e1
Slate Purple:       #667eea
Light Gray:         #e5e7eb
Purple:             #9f7aea
Lilac:              #a78bfa
Magenta:            #c084fc
Medium Purple:      #b794f6
```

## Page stylesheets

### doc.css

Layout and typography for the privacy policy and the terms of service: section headers, lists and links.

Used by: the privacy policy and terms of service pages.

### home.css

The home page: cards with metrics, quick action buttons, overview statistics and the card grid.

Used by: the home page and the manual annotation pages.

### detection-tracking.css

The tracking page: the heatmap SVG, the timeline controls, the zone table, the participant indicators and the analysis status badges.

Used by: the detection and tracking page.

### experiments.css

The experiment overview: experiment cards, tabs, search and filter controls, status badges, the archive and restore buttons, the form for a new experiment and the empty state.

Used by: the experiment overview and the add-experiment page.

### manual-annotation.css

The labeling interface: summary boxes, job cards with progress bars, modals, the person selection grid, the image grid, loading states, toasts and the saving overlay.

Used by: the manual annotation pages.

### help.css

The help page: the topic cards, the FAQ accordion, note, alert and warning boxes, step lists, the legal cards and the contact button in the footer.

Used by: the help page.

### profile.css

The profile page: the header with avatar, the photo upload area, form fields, modals, the security notice and the stats cards.

Used by: the profile page and the add-experiment form.

### sign-up.css

The login and sign-up pages: background patterns and gradients, the card with the form, password strength indicators, validation messages, the submit button with its loading state, the footer links and the success animation.

Used by: the login and sign-up pages.

### single-experiment.css

The experiment detail page: the back button, the header, metric cards, the two-column layout, panels, the heatmap, the timeline controls, the zone table, the transcript, emotion tags and the action buttons.

Used by: the experiment detail page.

### speech-to-text.css

The speech-to-text page: the content grid, cards and column stacks, coloured icons, scrollable transcript areas with a custom scrollbar, action items, mixed-emotion moments, emotion tags, questions and transcript rows.

Used by: the speech-to-text page.

## How the files are organised

Every file is split into sections with a header like this:

```css
/* ==================== Section Name ==================== */
```

Typical sections are layout and grid, typography, cards, forms, buttons, colours, animations and responsive rules. The headers make it quick to find the styles you need.

## Design guidelines

Spacing:
- `gap` values: `0.5rem`, `1rem`, `1.5rem`, `2rem`
- padding: `0.75rem`, `1rem`, `1.5rem`, `2rem`

Border radius:
- small, `6px`: small components and tags
- medium, `10px` or `12px`: form fields and buttons
- large, `16px` or `20px`: cards and main containers

Box shadows:
- light: `0 2px 8px rgba(0, 0, 0, 0.05)`
- medium: `0 4px 12px rgba(0, 0, 0, 0.08)`
- heavy: `0 10px 30px rgba(0, 0, 0, 0.12)`

Transitions:
- standard: `all 0.3s ease`
- quick: `all 0.2s ease`
- smooth: `all 0.5s ease`

## Good practice

1. Load `base.css` first and put page-specific overrides in the page stylesheet:
   ```html
   <link rel="stylesheet" href="{{ url_for('static', filename='css/base.css') }}">
   <link rel="stylesheet" href="{{ url_for('static', filename='css/experiments.css') }}">
   ```
2. Put new styles in the right section, or start a new section with the standard header.
3. Use the colours from the palette above.
4. Add rules for the breakpoints the files use: `max-width: 768px` for phones, `max-width: 992px` and `max-width: 1024px` for tablets, and `max-width: 1200px` for smaller laptops.
5. Use clear class names and section headers instead of many inline comments.
6. Keep related styles, such as button variants, in one section.

## Getting started

If you are new to the code, read `base.css` first, then the stylesheet of the page you are working on. Use the section headers to find your way and follow the patterns that are already there.

To add styles:

1. Decide whether the style is global (`base.css`) or belongs to one page.
2. Find the right section or create one.
3. Follow the existing naming and formatting.
4. Update this README when you add a file or a large section.

## Common selectors

Cards:
- `.card`: general card with a shadow
- `.overview-card`: overview card on the home page
- `.experiment-card`: card in the experiment overview

Buttons:
- `.btn-primary`: main action
- `.btn-secondary`: secondary action
- `.btn-action`: action button variant
- `.btn-feature`: call to action for a feature

Layout:
- `.container`: main content wrapper
- `.header-section`: header area at the top
- `.content-grid`: grid container
- `.column-stack`: vertical stack

Status and badges:
- `.status-badge`: status indicator
- `.card-badge`: badge on a card
- `.emotion-tag`: emotion tag
- `.analysis-status-badge`: analysis status

## Troubleshooting

If styles don't apply:
1. Check that the CSS file is linked in the template.
2. Check the file name; it is case-sensitive on Linux and macOS.
3. Clear the browser cache (Ctrl+Shift+Delete).
4. Look for specificity conflicts in the browser DevTools.

If the layout breaks on small screens:
1. Add the right media query breakpoints.
2. Test on real devices or in the DevTools device view.
3. Look for fixed widths that should be flexible.

If a colour looks wrong:
1. Compare the hex code with the palette.
2. Check opacity and transparency values.
3. Check the state (normal, hover, active).

## Resources

- Colour palette: see [base.css](#basecss) above.
- Spacing scale: see [Design guidelines](#design-guidelines).
- Icons: Font Awesome, loaded from the cdnjs CDN in `base.html`.
- Fonts: system fonts (see the typography section in `base.css`).

---

Last updated: December 2026

Developed by: Ayumi K.
