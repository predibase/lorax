"""Resolve ``oci://`` model ids to a local path.

A model published as a CNCF ModelPack (https://github.com/modelpack/model-spec)
artifact lives in an ordinary container registry, so it reuses the registry,
credentials, mirroring and air-gap tooling a deployment already has for
container images.

Acquisition is delegated to a running ``llmman serve``
(https://github.com/llmmanorg/llmman), which already implements the ModelPack
media types, registry auth, resumable blob download and a content-addressed
store.

This maps onto LoRAX's existing two-step launch: ``download-weights`` performs the
pull through the daemon, and ``serve`` only asks where the bytes landed
(``llmman resolve --no-pull``), so the model is never fetched twice and the
serve step does no network I/O of its own.

An explicit ``oci://`` scheme is required rather than sniffing a bare
``registry/name:tag``: that shape is indistinguishable from a HuggingFace repo
id (``org/model``), so guessing would silently hijack existing deployments.
"""

from loguru import logger

from lorax_server.utils import llmman

SCHEME = "oci://"


def is_oci_ref(model_id) -> bool:
    """Whether ``model_id`` carries the ``oci://`` scheme."""
    if not model_id:
        return False
    return str(model_id).lower().startswith(SCHEME)


def strip_scheme(model_id) -> str:
    """Drop the ``oci://`` prefix, leaving the bare registry reference."""
    text = str(model_id)
    if is_oci_ref(text):
        return text[len(SCHEME) :]
    return text


def _reference(model_id) -> str:
    reference = strip_scheme(model_id).strip()
    if not reference:
        raise ValueError(f"empty OCI model reference: {model_id!r}")
    return reference


def download(model_id) -> str:
    """Pull an ``oci://`` model through llmman and return the local path.

    Used by the download-weights step.
    """
    reference = _reference(model_id)

    def _progress(status, completed, total):
        if total:
            logger.info(f"llmman: {status} ({completed}/{total} bytes)")
        else:
            logger.info(f"llmman: {status}")

    return llmman.pull_and_resolve(reference, progress=_progress)


def local_path(model_id) -> str:
    """Report where a previously pulled ``oci://`` model landed.

    Used by the serve step: ``--no-pull`` means this never reaches the network,
    so a missing model is an error telling the user to run download-weights
    rather than a silent second download.
    """
    reference = _reference(model_id)
    return llmman.resolve(reference)
