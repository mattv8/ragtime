import pytest
from pydantic import ValidationError

from ragtime.indexer.models import SHELL_TOOL_TYPES, SolidworksConnectionConfig, ToolType
from ragtime.solidworks.linking import any_effective_write, effective_link_write, hidden_pdm_config_ids, links_of


def test_solidworks_type_and_config_defaults():
    assert ToolType("solidworks") is ToolType.SOLIDWORKS
    assert ToolType.SOLIDWORKS not in SHELL_TOOL_TYPES
    config = SolidworksConnectionConfig(host="example", user="alice")
    assert (config.solidworks_version, config.instance_mode, config.max_instances, config.idle_shutdown_seconds) == (None, "background", 1, 900)
    assert config.pdm_links == []


def test_solidworks_auto_update_host_defaults_on_and_round_trips():
    assert SolidworksConnectionConfig(host="example", user="alice").auto_update_host is True
    config = SolidworksConnectionConfig.model_validate({"host": "example", "user": "alice", "auto_update_host": False})
    assert config.auto_update_host is False
    assert config.model_dump()["auto_update_host"] is False


def test_solidworks_pdm_folders_normalized():
    config = SolidworksConnectionConfig.model_validate(
        {"host": "example", "user": "alice", "pdm_tool_id": "pdm", "pdm_allow_write": True, "pdm_approved_folders": ["/Design/Parts"]}
    )
    assert config.model_dump()["pdm_links"] == [{"pdm_tool_id": "pdm", "allow_write": True, "approved_folders": [r"\Design\Parts"]}]
    assert not {"pdm_tool_id", "pdm_allow_write", "pdm_approved_folders"} & config.model_dump().keys()


@pytest.mark.parametrize("folders", [[r"\ "], ["\\"], [r"\A", r"\a"], [r"\A", r"\A\B"], ["relative"], [rf"\A{i}" for i in range(26)]])
def test_solidworks_pdm_folders_reject_invalid(folders):
    with pytest.raises(ValidationError):
        SolidworksConnectionConfig.model_validate({"host": "example", "user": "alice", "pdm_links": [{"pdm_tool_id": "pdm", "approved_folders": folders}]})


def test_solidworks_multiple_links_and_legacy_validation():
    base = {"host": "example", "user": "alice"}
    links = [{"pdm_tool_id": str(i)} for i in range(10)]
    assert len(SolidworksConnectionConfig.model_validate({**base, "pdm_links": links}).pdm_links) == 10
    for invalid in (links + [{"pdm_tool_id": "extra"}], [links[0], links[0]], [{"pdm_tool_id": ""}]):
        with pytest.raises(ValidationError):
            SolidworksConnectionConfig.model_validate({**base, "pdm_links": invalid})
    with pytest.raises(ValidationError, match="Approved folders need a linked PDM tool"):
        SolidworksConnectionConfig.model_validate({**base, "pdm_approved_folders": [r"\A"]})
    assert SolidworksConnectionConfig.model_validate({**base, "pdm_links": [], "pdm_tool_id": "old"}).pdm_links == []
    with pytest.raises(ValidationError):
        SolidworksConnectionConfig.model_validate({**base, "pdm_links": None, "pdm_tool_id": "old"})


def test_link_helpers():
    link = {"pdm_tool_id": "pdm", "allow_write": True, "approved_folders": [r"\A"]}
    config = {"allow_write": True, "connection_config": {"pdm_links": [link, {}, None]}}
    assert links_of(config) == [link]
    assert links_of(config["connection_config"]) == [link]
    assert effective_link_write(config, link)
    assert any_effective_write(config)
    assert not any_effective_write({**config, "allow_write": False})
    assert not effective_link_write(config, {**link, "approved_folders": []})
    legacy = {"allow_write": True, "connection_config": {"pdm_tool_id": "pdm", "pdm_approved_folders": [r"\A"]}}
    assert links_of(legacy) == [link]
    assert not links_of(legacy, legacy_allow_write=False)[0]["allow_write"]
    assert links_of({"pdm_links": None, "pdm_tool_id": "pdm"}) == []
    configs = [
        {"id": "pdm", "tool_type": "solidworks_pdm"},
        {"id": "other", "tool_type": "solidworks_pdm"},
        {"tool_type": "solidworks", "enabled": True, **config},
        {"tool_type": "solidworks", "enabled": False, "connection_config": {"pdm_tool_id": "other"}},
    ]
    assert hidden_pdm_config_ids(iter(configs)) == {"pdm"}


@pytest.mark.parametrize(
    ("field", "lower", "upper"),
    [("solidworks_version", 2022, 2035), ("max_instances", 1, 4), ("idle_shutdown_seconds", 60, 86400)],
)
def test_solidworks_config_ranges(field, lower, upper):
    for value in (lower, upper):
        assert getattr(SolidworksConnectionConfig(host="example", user="alice", **{field: value}), field) == value
    for value in (lower - 1, upper + 1):
        with pytest.raises(ValidationError):
            SolidworksConnectionConfig(host="example", user="alice", **{field: value})


def test_solidworks_config_modes_and_ssh_fields():
    with pytest.raises(ValidationError):
        SolidworksConnectionConfig(host="example", user="alice", instance_mode="invalid")  # pyright: ignore[reportArgumentType] - deliberately invalid mode
    config = SolidworksConnectionConfig(
        host="example",
        user="alice",
        instance_mode="attach",
        password="password",
        key_content="key",
        key_passphrase="passphrase",
        pairing_id="pair",
        transport="tunnel",
        host_keys=["host-key"],
    )
    assert (config.password, config.key_content, config.key_passphrase) == ("password", "key", "passphrase")
    assert (config.pairing_id, config.transport, config.host_keys) == ("pair", "tunnel", ["host-key"])
