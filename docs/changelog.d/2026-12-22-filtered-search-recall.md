## 2026-12-22: Filtered searches find every matching passage

- `LeannSearcher.search(metadata_filters=...)` ranked passages first and filtered them afterwards.
  When fewer than `top_k` matched it asked the backend for four times as many (#480), but with the
  same `complexity`. HNSW ends its search by `complexity` and not by the number of passages asked
  for, so every round visited the same part of the graph, and matching passages elsewhere were
  never found. On a synthetic index of 20,000 passages a filter with 20 matches returned 1.35 of 5
  results on average, and one with 200 matches returned 5 results of which only 63% were right.
  IVF had the same problem with the lists it does not probe.
- The filter is now evaluated on every passage, which reads the passage files and needs no model,
  and only the matching passages are ranked. HNSW and IVF score them exactly through a new optional
  backend method, `search_among()`. On HNSW a filter with too many matches for that uses the graph
  search, now with a `complexity` that grows together with the number of passages asked for.
  Backends without the method (DiskANN, FlashLib) always do the latter.
- An index with stored embeddings is still searched first, and reads every passage only when fewer
  than `top_k` of the nearest ones match. A recompute index embeds only the matches when they are
  few, and nothing when there are none.
