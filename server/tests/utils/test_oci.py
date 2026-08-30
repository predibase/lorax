"""`oci://` model ids resolve to a local path.

The scheme is explicit on purpose: a bare `registry/name:tag` is the same shape
as a HuggingFace repo id, so sniffing would hijack existing deployments.
"""

import os
from unittest import mock

import pytest

from lorax_server.utils import llmman
from lorax_server.utils.oci import (
    download,
    is_oci_ref,
    local_path,
    strip_scheme,
)


def test_recognizes_the_oci_scheme():
    assert is_oci_ref("oci://ghcr.io/org/model:tag")
    assert is_oci_ref("OCI://ghcr.io/org/model:tag")


@pytest.mark.parametrize(
    "value",
    [
        "meta-llama/Llama-3-8B",
        "ghcr.io/org/model:tag",
        "/local/path/to/model",
        "s3://bucket/key",
        "",
        None,
    ],
)
def test_leaves_every_other_shape_alone(value):
    # A bare HF repo id must never be claimed.
    assert not is_oci_ref(value)


def test_strips_the_scheme_only_when_present():
    assert strip_scheme("oci://ghcr.io/org/model:tag") == "ghcr.io/org/model:tag"
    assert strip_scheme("OCI://ghcr.io/org/model:tag") == "ghcr.io/org/model:tag"
    assert strip_scheme("meta-llama/Llama-3-8B") == "meta-llama/Llama-3-8B"


@pytest.mark.parametrize("ref", ["oci://", "oci://   "])
def test_rejects_an_empty_reference(ref):
    with pytest.raises(ValueError):
        download(ref)
    with pytest.raises(ValueError):
        local_path(ref)


def test_download_pulls_through_the_daemon():
    with mock.patch(
        "lorax_server.utils.oci.llmman.pull_and_resolve",
        return_value="/resolved",
    ) as acquire:
        assert download("oci://ghcr.io/org/model:tag") == "/resolved"
    assert acquire.call_args[0][0] == "ghcr.io/org/model:tag"
    assert acquire.call_args[1]["progress"] is not None


def test_local_path_does_not_pull():
    """serve must never re-download: --no-pull is what guarantees that."""
    with (
        mock.patch("lorax_server.utils.oci.llmman.resolve", return_value="/resolved") as resolve,
        mock.patch("lorax_server.utils.oci.llmman.pull_and_resolve") as acquire,
    ):
        assert local_path("oci://ghcr.io/org/model:tag") == "/resolved"
    resolve.assert_called_once_with("ghcr.io/org/model:tag")
    acquire.assert_not_called()


@pytest.mark.parametrize(
    "host,want",
    [
        ("", "http://127.0.0.1:17434"),
        ("1.2.3.4:9999", "http://1.2.3.4:9999"),
        ("1.2.3.4", "http://1.2.3.4:17434"),
        # A wildcard bind is meaningful to the server but not to a client.
        ("0.0.0.0:9999", "http://127.0.0.1:9999"),
        ("[::]:9999", "http://[::1]:9999"),
    ],
)
def test_endpoint_parsing(host, want):
    with mock.patch.dict(os.environ, {llmman.HOST_ENV: host}):
        assert llmman.endpoint() == want


def test_binary_default_and_override():
    with mock.patch.dict(os.environ, {llmman.BIN_ENV: ""}):
        assert llmman.llmman_bin() == "llmman"
    with mock.patch.dict(os.environ, {llmman.BIN_ENV: "/opt/llmman"}):
        assert llmman.llmman_bin() == "/opt/llmman"
