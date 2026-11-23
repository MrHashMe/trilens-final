// Compact academic table & caption polish for TriLens Quarto Typst PDF output:
// prevents table cell overlap, keeps captions paired with preceding tables/figures,
// and avoids awkward blank pages.
#show table: set text(size: 8.0pt)
#set table(inset: (x: 4pt, y: 3.5pt))
#show heading: set block(sticky: true)
#show figure: set block(breakable: false)
