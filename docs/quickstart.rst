Quick Start Guide
=================

This guide will get you started with pyAVS in just a few minutes. On this page you'll see how to:

- Point pyAVS at a local copy of the dataset, or stream data on demand from AWS
- Load eye-tracking data, MEG data, or both together
- Retrieve the scene images, which pyAVS reconstructs on demand rather than shipping
- Apply source reconstruction to sensor-space epochs
- Run common tasks -- preprocessing, epoching, source reconstruction, batch jobs -- from the CLI
- Structure single- and multi-subject analyses
- Visualize MEG and eye-tracking data

.. tip::

   Prefer to run code rather than read it? `Open the interactive Colab quickstart
   <https://colab.research.google.com/github/KietzmannLab/pyavs/blob/main/examples/pyavs_colab_quickstart.ipynb>`__
   -- a ~15 minute, no-install walkthrough of raw MEG + eye tracking + a
   fixation-locked MEG comparison on one subject/session. The static source is at
   :doc:`examples/index` / ``examples/pyavs_colab_quickstart.ipynb`` in the repository.

Setup
-----

If you already have a local copy of the AVS dataset, install pyAVS and point it at that path:

.. code-block:: python

   import pyavs

   # Set path to your AVS dataset
   pyavs.set_data_path('/path/to/avs/dataset')

   # Check data availability
   availability = pyavs.check_data_availability(subject_id=1, session=1)
   print(availability)

No Local Data Yet? Load On Demand from AWS
--------------------------------------------------

Don't have the dataset downloaded (or don't want to download all of it)? The full AVS dataset
is hosted publicly on AWS S3 and loadable on demand, with no manual staging, AWS account, or
credentials required:

.. code-block:: python

   import pyavs

   avs = pyavs.open_remote()

   # Same call signatures as the local loaders below -- each fetches what it
   # needs from S3 on first use, caching locally (~/.cache/pyavs/kietzmannlab-avs
   # by default) so reruns skip the network.
   raw = avs.load_meg_raw(subject_id=1, session=1, run=1, preload=True)
   explog = avs.load_experiment_log(subject_id=1, session=1)
   epochs = avs.load_epochs(subject_id=1, session=1, event_type='fixation_scene')

All 5 subjects and all 10 sessions each are live -- see :doc:`data_access` for the full
breakdown, including content-indexed epoch queries (e.g. "every fixation on a dog") via
``avs.epochs(...).where(...)``. The rest of this guide
uses the local, ``set_data_path``-based API, but every example below also works against
``avs.data_path`` once populated, e.g. ``pyavs.set_data_path(avs.data_path)``.

Basic Workflow
--------------

Eye Tracking Only
~~~~~~~~~~~~~~~~~

Start with eye tracking analysis:

.. code-block:: python

   # Load eye tracking data for multiple subjects
   subjects = [1, 2, 3]
   sessions = [1, 2]
   
   explog, events = pyavs.load_and_preprocess_eye_tracking(
       subjects=subjects,
       sessions=sessions,
       preprocessed=True,
       fix_multi_saccades=True
   )
   
   # Add sequence information
   events = pyavs.add_fixation_sequence_position(events)
   events = pyavs.add_cross_event_information(events)
   
   # Map fixations to objects
   events_with_objects = pyavs.get_fixated_objects(events)
   
   print(f"Processed {len(events_with_objects)} events")

Scene Images
~~~~~~~~~~~~

The presented stimuli are not part of the release. The 4,080 scenes are crops of MS-COCO
photographs whose upstream Flickr licences do not permit redistribution, so ``stimuli/images/``
is empty or absent wherever you got the data. pyAVS retrieves them instead, downloading each
original from MS-COCO and reapplying the presentation transform, then caching the result under
your derivatives root so repeat calls skip the network.

One file has to be in place first. Each fetch resolves the image ``coco_url`` from the
per-image licence table ``stimuli/avs_scenes_all_licenses.parquet``, which ships with the
release and is roughly 150 KB. Pull that single file before fetching any image if you are
working from a partial copy of the dataset.

.. code-block:: python

   from pyavs import load_scenes
   from pyavs.layout import Layout

   # every scene, downloaded once on a cold cache and reused thereafter
   paths = load_scenes(scene_ids='all', download=True)

   # or one scene, by COCO image ID
   path = Layout(pyavs.get_data_path()).ensure_scene_image(151, download=True)

For gaze overlays, go through
:class:`EyeTrackingPlotter <pyavs.visualization.events_on_scene.EyeTrackingPlotter>`,
which chains the fetch with
the rescaling from stimulus size to display size and loads the fixations itself:

.. code-block:: python

   from pyavs import EyeTrackingPlotter
   from pyavs.config.config import PyAVSConfig

   plotter = EyeTrackingPlotter(subjects=1, sessions=1, config=PyAVSConfig())
   plotter.plot_scene(scene_id=151, show_sequence=True)

The transform is a centre crop to the 947:710 aspect ratio followed by a Lanczos resize to
947 x 710 px, matching the presented stimuli (see :doc:`methods/stimuli`). The geometry it
reproduces is exact, which is what gaze-to-pixel mapping depends on. The pixel values are
not, because the reconstruction re-encodes JPEG. The segmentation masks under
``stimuli/annotations/`` were transformed with the same crop and resize, so they align with
the reconstructed images pixel-for-pixel. :doc:`dataset/overview` covers the licence table
and the annotation masks in more detail.

MEG + Eye Tracking
~~~~~~~~~~~~~~~~~~

Complete MEG and eye tracking workflow:

.. code-block:: python

   # Load and preprocess both modalities
   subject_data = pyavs.load_and_preprocess(
       subject_id=1,
       session=1,
       include_meg=True,
       include_eye=True,
       preprocess_meg=True,
       apply_ica=True,  # Remove artifacts
       blocks=[1, 2, 3]  # Specific blocks
   )
   
   # Create MEG epochs locked to eye tracking events
   epochs, events = pyavs.get_epochs(
       subject_data,
       event_type='fixation',
       sensor_type='meg',
       tmin=-0.2,
       tmax=0.5,
       baseline=(-0.2, 0)
   )
   
   print(f"Created {len(epochs)} fixation-locked epochs")

Source Reconstruction
~~~~~~~~~~~~~~~~~~~~~

Perform source-level analysis. Forward models ship precomputed with the released dataset --
one per subject, under ``derivatives/freesurfer/`` -- so :func:`pyavs.load_forward_model`
finds them automatically; see :doc:`methods/source_reconstruction` for how they were built.

.. code-block:: python

   forward_model = pyavs.load_forward_model(subject_id=1, session=1)

   # Apply beamformer source reconstruction
   source_data = pyavs.apply_source_reconstruction(
       epochs,
       forward_model,
       method='beamformer'
   )

   # Extract data from visual ROIs
   roi_labels = pyavs.get_glasser_roi_labels('high_visual')
   roi_data = pyavs.extract_roi_data(
       source_data,
       forward_model['src'],
       roi_labels
   )

   # Compute population codes for different conditions
   pop_codes = pyavs.compute_population_codes(
       source_data,
       events_metadata=events,
       conditions=['object_category'],
       time_window=(0.1, 0.3),
       times=epochs.times,
   )

   print(f"Population codes computed for {len(pop_codes)} conditions")

Command Line Interface
----------------------

pyAVS provides a powerful CLI for common tasks:

Data Availability
~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Check what data is available
   pyavs check-data --subject 1 --session 1 --data-path /path/to/data

Preprocessing
~~~~~~~~~~~~~

.. code-block:: bash

   # Preprocess MEG + eye tracking data
   pyavs preprocess --subject 1 --session 1 --blocks 1 2 3 --apply-ica

Epoch Creation
~~~~~~~~~~~~~~

.. code-block:: bash

   # Create fixation-locked MEG epochs
   pyavs create-epochs --subject 1 --session 1 \
       --event-type fixation --sensor-type meg \
       --tmin -0.2 --tmax 0.5 --save

Source Reconstruction
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Run beamformer source reconstruction
   pyavs source-reconstruction --subject 1 --session 1 \
       --method beamformer --save-source-data

Batch Processing
~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Process multiple subjects in parallel
   pyavs batch --subjects 1 2 3 4 5 --sessions 1 2 \
       --workflow preprocess --parallel --n-jobs 4

Configuration
~~~~~~~~~~~~~

.. code-block:: bash

   # Set up configuration
   pyavs setup --data-path /path/to/avs/dataset \
       --freesurfer-dir /usr/local/freesurfer/subjects \
       --create-config

Common Patterns
---------------

Single Subject Analysis
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Complete single-subject pipeline
   def analyze_subject(subject_id, session):
       # Load data
       data = pyavs.load_and_preprocess(
           subject_id, session,
           include_meg=True,
           include_eye=True,
           apply_ica=True
       )
       
       # Create epochs
       epochs, events = pyavs.get_epochs(
           data, 'fixation', 'meg'
       )
       
       # Analyze evoked responses
       evoked = epochs.average()
       
       return evoked, events
   
   # Run analysis
   evoked, events = analyze_subject(1, 1)
   print(f"Evoked response computed from {len(events)} fixations")

Multi-Subject Analysis
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Analyze multiple subjects
   subjects = [1, 2, 3, 4, 5]
   sessions = [1, 2]
   
   all_evoked = []
   all_events = []
   
   for subject in subjects:
       for session in sessions:
           try:
               evoked, events = analyze_subject(subject, session)
               all_evoked.append(evoked)
               all_events.append(events)
               print(f"✓ Subject {subject}, Session {session}")
           except Exception as e:
               print(f"✗ Subject {subject}, Session {session}: {e}")
   
   print(f"Successfully processed {len(all_evoked)} datasets")

Advanced MEG-ET Integration
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Load raw MEG data for one run/block
   meg_raw = pyavs.load_meg_raw(subject_id=1, session=1, run=1)

   # Load eye tracking events
   eye_events = subject_data['eye_events']

   # Create precisely time-locked epochs -- returns (epochs, epochs_dataframe)
   aligned_epochs, aligned_epochs_df = pyavs.create_et_event_epochs(
       meg_raw,
       eye_events,
       event_type='fixation',
       tmin=-0.2,
       tmax=0.8,
       baseline=(-0.2, 0)
   )

   print(f"Created {len(aligned_epochs)} precisely aligned epochs")

Visualization
~~~~~~~~~~~~~

.. code-block:: python

   import matplotlib.pyplot as plt
   
   # Plot evoked responses
   evoked.plot(spatial_colors=True, gfp=True)
   plt.title('Fixation-locked MEG Response')
   
   # Plot topography at specific times
   evoked.plot_topomap(
       times=[0.1, 0.15, 0.2, 0.25, 0.3],
       ch_type='mag'
   )
   
   # Plot eye tracking events
   fixations = events[events['type'] == 'fixation']
   plt.figure(figsize=(12, 6))
   plt.scatter(fixations['start_time'], fixations['pos_x'], 
              s=fixations['duration']*10, alpha=0.6)
   plt.xlabel('Time (s)')
   plt.ylabel('X Position')
   plt.title('Fixation Patterns')
   plt.show()

Next Steps
----------

- Explore the :doc:`tutorials/index` for detailed walkthroughs
- Check out :doc:`examples/index` for complete analysis scripts
- Read the :doc:`api/index` for detailed function documentation
- See :doc:`reference/faq` for answers to common questions

Getting Help
------------

- **Documentation**: https://pyavs.readthedocs.io/
- **GitHub Issues**: https://github.com/KietzmannLab/pyavs/issues
- **Email Support**: phsulewski@gmail.com