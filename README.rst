.. badges

    .. image:: https://img.shields.io/conda/vn/conda-forge/torch_kmeans.svg
        :alt: Conda-Forge
        :target: https://anaconda.org/conda-forge/torch_kmeans
    .. image:: https://pepy.tech/badge/torch_kmeans/month
        :alt: Monthly Downloads
        :target: https://pepy.tech/project/torch_kmeans
    .. image:: https://coveralls.io/repos/github/jokofa/torch_kmeans/badge.svg?branch=master
      :alt: Coveralls
      :target: https://coveralls.io/github/jokofa/torch_kmeans?branch=master


.. image:: https://img.shields.io/pypi/pyversions/torch-kmeans
    :alt: pyversions
    :target: https://img.shields.io/pypi/pyversions/torch-kmeans

.. image:: https://img.shields.io/pypi/wheel/torch-kmeans
    :alt: wheel
    :target: https://img.shields.io/pypi/wheel/torch-kmeans

.. image:: https://img.shields.io/pypi/v/torch-kmeans.svg
    :alt: Latest Version
    :target: https://pypi.org/project/torch_kmeans/

.. image:: https://readthedocs.org/projects/torch_kmeans/badge/?version=latest
    :alt: ReadTheDocs
    :target: https://torch_kmeans.readthedocs.io/en/stable/

.. image:: torch_kmeans-logo.png
      :align: center
      :alt: torch_kmeans-logo
      :target: ./torch_kmeans-logo.png

|

============
torch_kmeans
============

   PyTorch implementations of KMeans, Soft-KMeans and Constrained-KMeans


torch_kmeans features implementations of the well known k-means algorithm
as well as its soft and constrained variants.

All algorithms are completely implemented as `PyTorch <https://pytorch.org/>`_ modules
and can be easily incorporated in a PyTorch pipeline or model.
Therefore, they support execution on GPU as well as working on (mini-)batches of data.
Moreover, they also provide a `scikit-learn <https://scikit-learn.org/>`_ style interface featuring

.. code-block:: python

   model.fit(), model.predict() and model.fit_predict()


functions.

-> `view official documentation <https://torch-kmeans.readthedocs.io/en/latest/>`_


Highlights
===========
- Fully implemented in PyTorch. (PyTorch and Numpy are the only package dependencies!)
- GPU support like native PyTorch.
- PyTorch script JIT compiled for most performance sensitive parts.
- Works with mini-batches of samples:
   - each instance can have a different number of clusters.
- Constrained Kmeans works with cluster constraints like:
   - a max number of samples per cluster or,
   - a maximum weight per cluster, where each sample has an associated weight.
- SoftKMeans is a fully differentiable clustering procedure and
  can readily be used in a PyTorch neural network model which requires backpropagation.
- Unit tested against the scikit-learn KMeans implementation.
- Reproducible per-cloud randomized initialization via identities
  (``ids``): the same cloud with the same random configuration yields the same
  initialization, multi-start best inertia and labels even after re-batching.
- GPU execution enables very fast computation even for
  large batch size or very high dimensional feature spaces
  (see `speed comparison <https://github.com/jokofa/torch_kmeans/tree/master/examples/notebooks/speed_comparison.ipynb>`_)

Identity based replay
=====================
Randomized center initialization is seeded once per batch by default, so the
draws of one point cloud depend on its batch position and on the other clouds
in the same call. Pass one identity per cloud via ``ids`` to make each cloud's
random process reproducible on its own:

.. code-block:: python

   import torch
   from torch_kmeans import KMeans

   model = KMeans(init_method="k-means++", n_clusters=4, num_init=8, seed=123)
   x = torch.randn((4, 20, 2))       # (BS, N, D)
   ids = [101, 102, 103, 104]        # one identity per point cloud

   res_a = model(x, k=4, ids=ids)    # e.g. batch of 4 clouds
   res_b = model(x[2:3], k=4, ids=ids[2:3])  # the same cloud on its own
   # res_b.labels[0] == res_a.labels[2] and the best inertia is identical

With ``ids`` the initialization, the selection of the best restart and the
resulting cluster assignment of a cloud are independent of its batch position,
of the batch size and of which other clouds take part. Identities only key a
private random stream (per cloud) and do not change the sampling law of the
selected ``init_method``; the caller's global random state is never advanced or
consumed. All init methods (``rnd``, ``k-means++``, ``ckm++``) follow this
semantics, and calls without ``ids`` keep the previous batch-wide behavior.

Installation
=============

Simply install from PyPI

.. code-block:: console

   pip install torch-kmeans


Usage
============
Pytorch style usage

.. code-block:: python

   import torch
   from torch_kmeans import KMeans

   model = KMeans(n_clusters=4)

   x = torch.randn((4, 20, 2))   # (BS, N, D)
   result = model(x)
   print(result.labels)


Scikit-learn style usage

.. code-block:: python

   import torch
   from torch_kmeans import KMeans

   model = KMeans(n_clusters=4)

   x = torch.randn((4, 20, 2))   # (BS, N, D)
   model = model.fit(x)
   labels = model.predict(x)
   print(labels)

or

.. code-block:: python

   import torch
   from torch_kmeans import KMeans

   model = KMeans(n_clusters=4)

   x = torch.randn((4, 20, 2))   # (BS, N, D)
   labels = model.fit_predict(x)
   print(labels)


Examples
============
You can find more examples and usage in the
`detailed example notebooks <https://github.com/jokofa/torch_kmeans/tree/master/examples>`_.
