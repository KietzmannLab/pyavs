Active Visual Semantics
=======================

.. rst-class:: page-subtitle

A large-scale MEG and eye-tracking dataset for understanding visual intelligence in action

AVS records 306-channel MEG and 1000 Hz eye tracking while five participants freely explore
4,080 natural scenes over ten sessions each. Fixations carry object category labels, and the
release adds pupil dynamics, caption-relevance annotations, and structural MRI for source
reconstruction.

.. raw:: html

   <div class="pyavs-video">
     <video controls loop muted playsinline preload="metadata"
            src="_static/videos/retinal_sampling_000000078762_warped_scene.mp4"
            title="Gaze-contingent retinal sampling of an AVS scene-viewing trial"></video>
   </div>

.. rst-class:: pyavs-video-note

Gaze-contingent retinal sampling during one AVS trial: the scene foveated at the current
gaze point (left), resampled onto the retina (right). [#retina]_

pyAVS
---------

.. image:: https://img.shields.io/badge/License-MIT-yellow.svg
   :target: https://opensource.org/licenses/MIT
   :alt: License: MIT

**pyAVS** is the companion Python package for the AVS dataset. It covers data loading, MEG
and eye-tracking preprocessing, scene and caption handling, and source reconstruction.

:bdg-primary:`5 participants` :bdg-primary:`10 sessions each` :bdg-primary:`4,080 scenes`
:bdg-primary:`200,000+ fixation epochs` :bdg-primary:`306-channel MEG`
:bdg-primary:`1000 Hz eye tracking`

What Is AVS?
----------------

.. note::

   AVS is described in Sulewski, Amme, König, Hebart & Kietzmann (2026), currently available
   as a preprint (arXiv:2609.01055) -- see :doc:`reference/citation`. The summary below is
   drawn from the abstract of that paper.

Existing neuroimaging datasets of this scale rely on passive viewing with enforced central
fixation. AVS instead records brain activity during active scene exploration, including
self-generated saccades and fixations. Five participants freely explored 4,080 natural scenes
over 10 sessions each. A semantic captioning task on 25% of trials links gaze
to scene understanding and memory. Alongside neural and behavioural data, AVS includes
per-fixation object category labels, human-rated caption-relevance annotations, pupil
dynamics, and individual head-stabilization casts paired with structural MRI scans for
precise cross-session source reconstruction.

.. figure:: _static/images/avs-overview.png
   :alt: AVS dataset overview combining MEG recordings and eye tracking with natural scene understanding
   :width: 100%

   Dataset design combining MEG recordings and eye tracking with natural scene understanding.
   Adapted from Sulewski et al., 2026.

Getting Started
--------------------

.. grid:: 2
   :gutter: 3

   .. grid-item-card:: Installation
      :link: installation
      :link-type: doc

      Install pyAVS and configure your local copy of the dataset.

   .. grid-item-card:: Dataset at a Glance
      :link: dataset_at_a_glance
      :link-type: doc

      Key numbers, modalities, and a task-oriented "what do I need?" guide.

   .. grid-item-card:: Quickstart
      :link: quickstart
      :link-type: doc

      Load MEG + eye-tracking data and build your first epochs in a few minutes.

   .. grid-item-card:: Data Access
      :link: data_access
      :link-type: doc

      The full dataset is loadable on demand from AWS. How to download only the parts you
      need.

Citation
------------

If you use the AVS dataset or pyAVS, please cite the dataset paper:

    Sulewski, P., Amme, C., König, P., Hebart, M. N., & Kietzmann, T. C. (2026). *Active
    Visual Semantics: A large-scale MEG and eye-tracking dataset for understanding visual
    intelligence in action.* arXiv:2609.01055 [q-bio.NC].

See :doc:`reference/citation` for the full citation, BibTeX, and how to cite the software.

Contributors
----------------

Philip Sulewski, Carmen Amme, Peter König, Martin N. Hebart, and Tim C. Kietzmann.
Corresponding: phsulewski@gmail.com, tim.kietzmann@uni-osnabrueck.de.

.. toctree::
   :maxdepth: 1
   :caption: Getting Started
   :hidden:

   installation
   dataset_at_a_glance
   quickstart
   data_access

.. toctree::
   :maxdepth: 1
   :caption: Dataset
   :hidden:

   dataset/overview
   dataset/known_issues

.. toctree::
   :maxdepth: 1
   :caption: Methods
   :hidden:

   methods/index

.. toctree::
   :maxdepth: 1
   :caption: Example Analyses
   :hidden:

   analyses/index

.. toctree::
   :maxdepth: 2
   :caption: Python Package
   :hidden:

   package/index
   tutorials/index
   examples/index
   api/index

.. toctree::
   :maxdepth: 1
   :caption: Reference
   :hidden:

   reference/citation
   reference/faq
   reference/terms_of_use
   reference/contributing
   reference/license

Indices and Tables
-----------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

.. rubric:: Footnotes

.. [#retina] Scene: MS-COCO image ``000000078762``, shown at the size used in the MEG
   experiment (947 × 710 px, 30.6° of visual angle wide); `source photo
   <http://farm4.staticflickr.com/3468/3908457423_968f115f80_z.jpg>`_ licensed `CC BY 2.0
   <http://creativecommons.org/licenses/by/2.0/>`_ via Flickr. Gaze: EyeLink samples
   recorded at 1000 Hz during one scene-viewing trial of a pilot recording using the AVS
   protocol, resampled to 30 fps. Retinal panel: ganglion-cell density warp, rendered with
   `RetinalSampling <https://github.com/dannydacosta/RetinalSampling>`_ (GPL-3.0). Scene panel:
   eccentricity-dependent blur, tuned for visibility rather than as a literal acuity model.
