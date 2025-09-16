// Some definitions presupposed by pandoc's typst output.
#let blockquote(body) = [
  #set text( size: 0.92em )
  #block(inset: (left: 1.5em, top: 0.2em, bottom: 0.2em))[#body]
]

#let horizontalrule = line(start: (25%,0%), end: (75%,0%))

#let endnote(num, contents) = [
  #stack(dir: ltr, spacing: 3pt, super[#num], contents)
]

#show terms: it => {
  it.children
    .map(child => [
      #strong[#child.term]
      #block(inset: (left: 1.5em, top: -0.4em))[#child.description]
      ])
    .join()
}

// Some quarto-specific definitions.

#show raw.where(block: true): set block(
    fill: luma(230),
    width: 100%,
    inset: 8pt,
    radius: 2pt
  )

#let block_with_new_content(old_block, new_content) = {
  let d = (:)
  let fields = old_block.fields()
  fields.remove("body")
  if fields.at("below", default: none) != none {
    // TODO: this is a hack because below is a "synthesized element"
    // according to the experts in the typst discord...
    fields.below = fields.below.abs
  }
  return block.with(..fields)(new_content)
}

#let empty(v) = {
  if type(v) == str {
    // two dollar signs here because we're technically inside
    // a Pandoc template :grimace:
    v.matches(regex("^\\s*$")).at(0, default: none) != none
  } else if type(v) == content {
    if v.at("text", default: none) != none {
      return empty(v.text)
    }
    for child in v.at("children", default: ()) {
      if not empty(child) {
        return false
      }
    }
    return true
  }

}

// Subfloats
// This is a technique that we adapted from https://github.com/tingerrr/subpar/
#let quartosubfloatcounter = counter("quartosubfloatcounter")

#let quarto_super(
  kind: str,
  caption: none,
  label: none,
  supplement: str,
  position: none,
  subrefnumbering: "1a",
  subcapnumbering: "(a)",
  body,
) = {
  context {
    let figcounter = counter(figure.where(kind: kind))
    let n-super = figcounter.get().first() + 1
    set figure.caption(position: position)
    [#figure(
      kind: kind,
      supplement: supplement,
      caption: caption,
      {
        show figure.where(kind: kind): set figure(numbering: _ => numbering(subrefnumbering, n-super, quartosubfloatcounter.get().first() + 1))
        show figure.where(kind: kind): set figure.caption(position: position)

        show figure: it => {
          let num = numbering(subcapnumbering, n-super, quartosubfloatcounter.get().first() + 1)
          show figure.caption: it => {
            num.slice(2) // I don't understand why the numbering contains output that it really shouldn't, but this fixes it shrug?
            [ ]
            it.body
          }

          quartosubfloatcounter.step()
          it
          counter(figure.where(kind: it.kind)).update(n => n - 1)
        }

        quartosubfloatcounter.update(0)
        body
      }
    )#label]
  }
}

// callout rendering
// this is a figure show rule because callouts are crossreferenceable
#show figure: it => {
  if type(it.kind) != str {
    return it
  }
  let kind_match = it.kind.matches(regex("^quarto-callout-(.*)")).at(0, default: none)
  if kind_match == none {
    return it
  }
  let kind = kind_match.captures.at(0, default: "other")
  kind = upper(kind.first()) + kind.slice(1)
  // now we pull apart the callout and reassemble it with the crossref name and counter

  // when we cleanup pandoc's emitted code to avoid spaces this will have to change
  let old_callout = it.body.children.at(1).body.children.at(1)
  let old_title_block = old_callout.body.children.at(0)
  let old_title = old_title_block.body.body.children.at(2)

  // TODO use custom separator if available
  let new_title = if empty(old_title) {
    [#kind #it.counter.display()]
  } else {
    [#kind #it.counter.display(): #old_title]
  }

  let new_title_block = block_with_new_content(
    old_title_block, 
    block_with_new_content(
      old_title_block.body, 
      old_title_block.body.body.children.at(0) +
      old_title_block.body.body.children.at(1) +
      new_title))

  block_with_new_content(old_callout,
    block(below: 0pt, new_title_block) +
    old_callout.body.children.at(1))
}

// 2023-10-09: #fa-icon("fa-info") is not working, so we'll eval "#fa-info()" instead
#let callout(body: [], title: "Callout", background_color: rgb("#dddddd"), icon: none, icon_color: black, body_background_color: white) = {
  block(
    breakable: false, 
    fill: background_color, 
    stroke: (paint: icon_color, thickness: 0.5pt, cap: "round"), 
    width: 100%, 
    radius: 2pt,
    block(
      inset: 1pt,
      width: 100%, 
      below: 0pt, 
      block(
        fill: background_color, 
        width: 100%, 
        inset: 8pt)[#text(icon_color, weight: 900)[#icon] #title]) +
      if(body != []){
        block(
          inset: 1pt, 
          width: 100%, 
          block(fill: body_background_color, width: 100%, inset: 8pt, body))
      }
    )
}

#import "@preview/typpuccino:0.1.0": latte, frappe, macchiato, mocha
#import "@preview/cades:0.3.0": qr-code
#import emoji

#let poster(
  // The poster's size.
  size: "'36x24' or '48x36''",

  // The poster's title.
  title: "Paper Title",

  // Main message
  main_message: "Main message",

  // A string of author names.
  authors: "Author Names (separated by commas)",

  // Department name.
  departments: "Department Name",

  // University logo.
  univ_logo: "Logo Path",
  footer_logo: "Logo Path",
  main_image: "Logo Path",

  // Footer text.
  // For instance, Name of Conference, Date, Location.
  // or Course Name, Date, Instructor.
  footer_text: "Footer Text",

  // Any URL, like a link to the conference website.
  footer_url: "Footer URL",

  // Email IDs of the authors.
  footer_email_ids: "Email IDs (separated by commas)",

  // Color of the footer.
  footer_color: "Hex Color Code",

  // DEFAULTS
  // ========
  // For 3-column posters, these are generally good defaults.
  // Tested on 36in x 24in, 48in x 36in, and 36in x 48in posters.
  // For 2-column posters, you may need to tweak these values.
  // See ./examples/example_2_column_18_24.typ for an example.

  // Any keywords or index terms that you want to highlight at the beginning.
  keywords: (),

  // Number of columns in the poster.
  num_columns: "3",

  // University logo's scale (in %).
  univ_logo_scale: "100",

  // University logo's column size (in in).
  univ_logo_column_size: "10",

  // Title and authors' column size (in in).
  title_column_size: "20",

  // Poster title's font size (in pt).
  title_font_size: "48",
  main_message_font_size: "48",
  heading_font_size: "48",
  body_font_size: "48",

  // Authors' font size (in pt).
  authors_font_size: "36",

  // Footer's URL and email font size (in pt).
  footer_url_font_size: "30",

  // Footer's text font size (in pt).
  footer_text_font_size: "40",

  // Main font
  main_font: "Alegreya Sans",

  // The poster's content.
  body
) = {
  let sizes = size.split("x")
  //let width = float(sizes.at(0)) * 1in
  //let height = float(sizes.at(1)) * 1in
  let width = float(841) * 1mm
  let height = float(1189) * 1mm
  univ_logo_scale = int(univ_logo_scale) * 1%
  title_font_size = int(title_font_size) * 1pt
  main_message_font_size = int(main_message_font_size) * 1pt
  authors_font_size = int(authors_font_size) * 1pt
  num_columns = int(num_columns)
  univ_logo_column_size = int(univ_logo_column_size) * 1in
  title_column_size = int(title_column_size) * 1in
  footer_url_font_size = int(footer_url_font_size) * 1pt
  footer_text_font_size = int(footer_text_font_size) * 1pt
  heading_font_size = int(heading_font_size) * 1pt
  body_font_size = int(body_font_size) * 1pt

  // fix url
  let footer_url = footer_url.replace("\\", "")

  // Set the body font.
  set text(size: body_font_size, fill: latte.text, font: (main_font, "Noto Color Emoji",))

  // Configure the page.
  // This poster defaults to 36in x 24in.
  set page(
    width: width,
    height: height,
    // fill: latte.base,
    fill: white,
    margin: 
      (top: 1in, left: 2in, right: 2in, bottom: 2.8in),
    footer: [
      #set align(center)
      #set text(32pt)
      #move(
        dx: 0in, dy: -1in,
      block(
        fill: latte.surface0,
        width: 100% + 4in,
	height: 4in,
        inset: 0.4in,
        grid(
          columns: (1fr, 1fr, 1fr),
          rows: (2in),
          gutter: 0in,

            grid(columns: (2in, 1fr), qr-code(footer_url, color: latte.text, background: latte.base), align(left+horizon, text(footer_url_font_size, "  " + sym.arrow.l + " Scan for paper, code and more!")) ),
            align(center+horizon, text(footer_url_font_size, footer_text)),
            align(right+horizon, image(footer_logo))        
      )))
    ]
  )

  // Configure caption style
  show figure.caption: it => [
  #it.body
  ] 
  show figure.caption: set align(left)

  // Configure equation numbering and spacing.
  // set math.equation(numbering: "(1)")
  show math.equation: set block(spacing: 0.65em)

  // Configure lists.
  set enum(indent: 10pt, body-indent: 9pt)
  set list(indent: 10pt, body-indent: 9pt)

  // Configure headings.
  //set heading(numbering: "I.A.1.")
  set heading(numbering: "1.")
  show heading: it =>  context{
    // Find out the final number of the heading counter.
    let levels = counter(heading).get()
    let deepest = if levels != () {
      levels.last()
    } else {
      1
    }

    set text(24pt, weight: 400)
    if it.level == 1 [
      // First-level headings are centered smallcaps.
      #set align(left)
      #set text({ 32pt })
      #show: smallcaps
      #v(50pt, weak: true)
      #if it.numbering != none {
        h(7pt, weak: true)
      }
      #text(heading_font_size, it.body, fill: latte.peach)
      #v(35.75pt, weak: true)
    ] else if it.level == 2 [
      // Second-level headings are run-ins.
      #set text(style: "italic")
      #v(32pt, weak: true)
      #if it.numbering != none {
        numbering("i.", deepest)
        h(7pt, weak: true)
      }
      #it.body
      #v(10pt, weak: true)
    ] else [
      // Third level headings are run-ins too, but different.
      #if it.level == 3 {
        numbering("1)", deepest)
        [ ]
      }
      _#(it.body):_
    ]
  }


  stack(
  spacing: 0pt,
  move(
  dx: -2in, dy: -1in,
  block(fill: latte.peach, spacing: 0%, above: 0%, below: 0%, outset:0%, width: 100% + 4in, inset: 2in, align(center, text(main_message_font_size, main_message, fill: white)))
  ),
  move(
  dx: -2in, dy: -1in,
  block(fill: latte.surface0, spacing: 0%, above: 0%, below: 0%, outset: 0%, width: 100% + 4in, inset: 1in,
  align(left, text(title_font_size, title + "\n") + text(authors_font_size, authors, fill: latte.subtext0) + text(authors_font_size, " - "  + departments, fill: latte.subtext0))
  )
  )
  )

  v(-0.8in)

  // Show main image
  //align(center,
  //image(main_image, width: 100%)
  //)

  v(-0.5in)

  // Start three column mode and configure paragraph properties.
  show: columns.with(num_columns, gutter: 64pt)
  set par(justify: false, first-line-indent: 0em)
  show par: set block(spacing: 0.65em)

  // Display the keywords.
  if keywords != () [
      #set text(24pt, weight: 400)
      #show "Keywords": smallcaps
      *Keywords* --- #keywords.join(", ")
  ]

  // Display the poster's contents.
  body

}

// Typst custom formats typically consist of a 'typst-template.typ' (which is
// the source code for a typst template) and a 'typst-show.typ' which calls the
// template's function (forwarding Pandoc metadata values as required)
//
// This is an example 'typst-show.typ' file (based on the default template  
// that ships with Quarto). It calls the typst function named 'article' which 
// is defined in the 'typst-template.typ' file. 
//
// If you are creating or packaging a custom typst template you will likely
// want to replace this file and 'typst-template.typ' entirely. You can find
// documentation on creating typst templates here and some examples here:
//   - https://typst.app/docs/tutorial/making-a-template/
//   - https://github.com/typst/templates

#show: doc => poster(
   title: [Bram de Wilde#super[1,3];, Max T. Rietberg#super[2];, Guillaume Lajoinie#super[1];, Jelmer M. Wolterink#super[3];], 
  // TODO: use Quarto's normalized metadata.
   authors: [#super[1];Physics of Fluids Group, #super[2];Multi-Modality Medical Imaging, #super[3];Department of Applied Mathematics], 
   main_message: [#strong[Steerable Anatomical Shape Synthesis with Implicit Neural Representations];], 
   departments: [University of Twente, The Netherlands], 
   size: "33.1x46.8", 

  // Institution logo.
  
   footer_logo: "images/logo/total.svg", 
  

  // Footer text.
  // For instance, Name of Conference, Date, Location.
  // or Course Name, Date, Instructor.
   footer_text: [contact\@bramdewilde.com], 

  // Any URL, like a link to the conference website.
   footer_url: "https:\/\/bramdewilde.com/shape-synthesis", 

  // Emails of the authors.
  

  // Color of the footer.
   footer_color: "ebcfb2", 

  // DEFAULTS
  // ========
  // For 3-column posters, these are generally good defaults.
  // Tested on 36in x 24in, 48in x 36in, and 36in x 48in posters.
  // For 2-column posters, you may need to tweak these values.
  // See ./examples/example_2_column_18_24.typ for an example.

  // Any keywords or index terms that you want to highlight at the beginning.
  

  // Number of columns in the poster.
   num_columns: 3, 

  // University logo's scale (in %).
   univ_logo_scale: 100, 

  // University logo's column size (in in).
   univ_logo_column_size: 4, 

  // Title and authors' column size (in in).
   title_column_size: 10, 

  // Font sizes (in pt)
   title_font_size: 60, 
   footer_url_font_size: 40, 
  
   authors_font_size: 42, 
   main_message_font_size: 130, 
   heading_font_size: 55, 
   body_font_size: 50, 

  // Main font
   main_font: "Alegreya Sans", 

  doc,
)

= Intro
<intro>
- Diverse synthetic anatomy is key in virtual trials.
- INRs can synthesize anatomy, but without explicit control over the outcome.
- We add #strong[steerability] to INRs, based on latent conditioning.

= Data
<data>
- 353 thyroid shapes from the TotalSegmentator dataset.
- Models are conditioned on three anatomical features:

+ Total thyroid volume.
+ The area of the isthmus: the bridge between the lobes.
+ Symmetry: defined as the IoU with a mirrored shape.

#place(
  bottom + left,
  dy: +15.2in,
  dx: +0.8in,
  image("images/edit-plot-with-arrows.png", width: 180%),
)
#colbreak()
= Model
<model>
#v(-0.5in)
#box(image("images/architecture.png"))

- Single coordinate-based ($arrow(x)$) MLP ($f_theta$) models all thyroids, encoding their SDF.
- Latent codes ($arrow(z)$) of size 64 are optimized during training.
- Anatomical features ($arrow(a)$) are added to the latent code.

#colbreak()
= Loss and disentanglement
<loss-and-disentanglement>
Loss combines SDF accuracy, L2 regularization and correlation:

#set text(
  size: 45pt
)
$ cal(L) = & sum_(arrow(x) in X) lr(||) f_theta (arrow(x) \, arrow(z)) - S D F (arrow(x)) lr(||)_2^2\
 & + lambda lr(||) arrow(z) lr(||)_2^2 + mu cal(L)_(c o r r) $

#set text(
  size: 50pt
)
Our loss term minimizes the #emph[Pearson Correlation Coefficient] between anatomical and latent features:

#set text(
  size: 45pt
)
$ cal(L)_(c o r r) = 1 / N sum_j^N lr(|frac(upright("Cov") (arrow(a) \, arrow(z)_j), sigma_a sigma_z)|) $

#set text(
  size: 50pt
)
= Results
<results>
+ Shapes are #strong[realistic];: randomly synthesized shapes are novel and follow the training distribution of volume, isthmus area and symmetry.
+ Shapes are #strong[steerable];: anatomical features of generated shapes correlate well with preset values.
+ Anatomical features can be controlled #strong[independently];: changing one feature leaves the others unchanged.

= Conclusion
<conclusion>
INRs enable realistic and diverse synthesis of thyroids, with disentangled control over anatomical features.

#set text(
  size: 38pt
)
#v(-0.1in)
#strong[Acknowledgement]

All authors acknowledge the funding from KWF, TKI-Life Sciences and Health and Seno Medical Instruments in project THYNAS+.
