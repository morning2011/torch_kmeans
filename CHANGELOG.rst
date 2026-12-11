=========
Changelog
=========

Unreleased
==========

Added
-----
- Identity based replay of randomized center initialization. Passing ``ids``
  (one identity per point cloud) to ``fit``/``fit_predict``/``forward`` seeds a
  private random stream per cloud from its identity and the model's ``seed``.
  The same identity with the same configuration reproduces the same
  initialization, multi-start best inertia and cluster assignment after
  re-batching or reordering. Each cloud's random process is independent of the
  other clouds and of the batch-wide ``k_max``; the sampling law of the chosen
  init method and the caller's global random state are unchanged. This applies
  to ``KMeans``, ``SoftKMeans`` and ``ConstrainedKMeans`` (``rnd``,
  ``k-means++`` and ``ckm++``; deterministic ``topk`` is unaffected). Calls
  without ``ids`` keep the previous batch-wide behavior.

Version 0.1
===========

...
