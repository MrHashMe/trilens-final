// Compact academic typography & layout polish for TriLens Quarto Typst PDF (<= 8 pages total):
// prevents table cell overlap, keeps captions paired with preceding tables/figures (0 orphans),
// and maintains crisp readability within strict A4 page limits.
#set par(leading: 0.54em, spacing: 0.65em)
#show table: set text(size: 7.3pt)
#show table: set par(justify: false)
#set table(inset: (x: 3.3pt, y: 2.2pt))
#show heading.where(level: 1): set text(size: 14pt)
#show heading.where(level: 2): set text(size: 11pt)
#show heading.where(level: 3): set text(size: 10pt)
#show heading: set block(sticky: true, above: 0.85em, below: 0.35em)
#show figure: set block(breakable: false)
#show image: set align(center)
