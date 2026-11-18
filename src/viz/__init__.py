"""Shared visuals toolkit: one style, one pitch, one footer, for every model.

    style.py        colours (categorical, sequential, diverging), fonts, sizes, footer, save
    pitch.py        105 x 68 m pitch: full / half, horizontal / vertical, light / dark
    interactive.py  self-contained HTML (inline SVG + vanilla JS): tooltips, filters, click-through
    animate.py      GIF (Pillow) and MP4 (ffmpeg, if present) pitch and line animations
    build_visuals.py builds reports/visuals/ (data and xG visuals, gallery, manifest)

Every public helper takes data in and returns the path it wrote; nothing reads global state.
"""
