# Rules for literature agents on polynomial selection (read fully before searching)

You are a literature-search agent for a research effort on polynomial selection for the
Number Field Sieve (GNFS and SNFS). You write ONE report file, named in your task, under
`/home/harryw/cuda-sieve-experimental/research/polysel/lit/`. You run no program except
web search and page fetch. You do not touch the GPU, build code, start background jobs, or
read the repository's source code. You write nothing outside `research/polysel/lit/`.
Earlier papers already fetched for a different effort are in `research/lit/pdf/` and
indexed in `research/lit/PDF_INDEX.md`; you may read those that are relevant to you.

## Privacy (hard)
Never put the user's name, e-mail address, machine name or project name in any web request,
query string or fetched URL. Search for the mathematics and the software only.

## Method
1. Search broadly first (Google Scholar-style queries, arXiv, IACR ePrint, HAL, CADO-NFS
   documentation and source, msieve source and README, mersenneforum threads, GitHub,
   PhD theses). Follow citations one hop in both directions (what it cites, who cites it).
2. For EVERY source you report, say how much you actually read: `full text`, `abstract`,
   or `snippet/title only`. Do not infer a method from an abstract and present it as read.
   A paper that looks like a match from its abstract is often a different method once read.
3. Self-check each paper before reporting it as true: does the claim match the text you
   read? Is the venue real? Is the result consistent with known facts?
4. Exclude crank papers and patently false ones, and list what you excluded and why, one
   line each.
5. Give numbers wherever the source gives them (costs in core-hours or core-years, speed-ups,
   parameters, digit sizes, record factorisations), with source and read-status per number.
6. Say per claim whether it is PROVEN, HEURISTIC, EMPIRICAL (measured in the source) or
   merely BELIEVED/FOLKLORE.
7. Collect every OPEN PROBLEM, "future work" item, or sentence of the form "no analogue is
   known" / "it would be interesting to" / "we do not know whether" that touches your
   problem. These sentences mark the places where something new may be found. Quote them
   with the page or section.

## Report structure (Markdown, plain complete sentences, short)
1. **Question** (one paragraph).
2. **Summary answer** (10 lines max): what is known, with numbers, and your confidence
   (high/medium/low) with the reason.
3. **Sources**, each: citation, URL(s) actually seen, read-status, what it says that
   matters here (3-6 lines), numbers.
4. **Open problems and "no analogue known" statements** (quoted, with location).
5. **Closest existing work** to anything that looks like a new idea you noticed.
6. **Excluded** sources and why.
7. **Wanted PDFs I could not open**, ordered by tier. Tiers: T0 = the track literally
   cannot start without it (one or two at most); T1 = extremely important, or reveals a
   possible cross-discipline idea, or you rank it top for your track without it blocking;
   T2 = important or could reveal new ideas; T3 = supplementary. Each entry: citation,
   URLs actually seen, what you want from it (the specific question), suggested filename
   `research/lit/pdf/<short-name>.pdf`.
8. **Questions the implementation agents should answer by measurement.**

Write the report with your file-writing tool, not with shell heredocs. Save a partial
report early and extend it, so nothing is lost if you are cut off. When finished, reply
with the file path and your 10-line summary answer only.
