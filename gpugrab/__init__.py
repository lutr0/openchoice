"""gpugrab: official-API-only cheap Google GPU grabber for OpenChoice training.

Providers are tried strictly in sequence (never raced):

1. Colab via the official ``googlecolab/google-colab-cli`` (``colab``) binary,
   spending prepaid Colab compute units (CU) under a hard ``max_cu`` cap.
2. Optional Compute Engine Spot / Flex-Start overflow via the official
   ``gcloud`` CLI, only when ``allow_gce_overflow`` is true *and*
   ``max_usd > 0`` (cash billing is disabled by default).

Everything defaults to a zero-mutation dry run; real provisioning requires
``dry_run: false`` in the spec *and* ``submit --yes`` on the command line.
"""

__version__ = "0.1.0"

from .spec import JobSpec, SpecError, load_spec, example_spec  # noqa: F401
