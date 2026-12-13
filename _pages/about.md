---
layout: about
title: about
permalink: /
subtitle: 

profile:
  align: right
  image: prof_pic.jpg # square crop of prof_pic.jpg
  image_circular: false # set to false for a square photo

selected_papers: true # lists papers marked selected={true} in _bibliography/papers.bib
social: true # social icons at the bottom of the page

announcements:
  enabled: false

latest_posts:
  enabled: true
  scrollable: true
  limit: 5
---

PhD @ Yale. Taking apart audio models to learn how they generalize, then making them better. Thinking next about task generalization in embodied AI.


<style>
  /* Layout tweaks for the about page */
  /* Photo and summary side by side, summary centred vertically against the photo */
  article { display: grid; grid-template-columns: minmax(0, 1fr) 200px; column-gap: 2.5rem; }
  article > * { grid-column: 1 / -1; }
  article > .profile { grid-column: 2; grid-row: 1; float: none !important; width: 100% !important; margin: 0 !important; }
  article > .clearfix { grid-column: 1; grid-row: 1; align-self: center; }
  article > .clearfix p:last-child { margin-bottom: 0; }
  /* More space and a light divider between sections */
  article > h2 { margin-top: 3rem; padding-top: 1.25rem; border-top: 1px solid rgba(128, 128, 128, 0.25); }
  /* Post list and publications flush with the left margin */
  .news table th, .news table td { padding-left: 0; }
  .publications ol.bibliography { padding-left: 0; }
  .publications .row > .abbr { display: none; }
  .publications .row > .col-sm-8 { flex: 0 0 100%; max-width: 100%; }
  /* Stack photo above summary on narrow screens */
  @media (max-width: 576px) {
    article { grid-template-columns: minmax(0, 1fr); }
    article > .profile { grid-column: 1; grid-row: auto; width: 200px !important; justify-self: center; margin: 0 0 1.5rem !important; }
    article > .clearfix { grid-column: 1; grid-row: auto; }
  }
</style>
