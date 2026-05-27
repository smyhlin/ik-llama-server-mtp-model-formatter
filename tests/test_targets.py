from ik_mtp_formatter.targets import catalogue_from_repo_files


def test_catalogue_groups_split_target_quant_and_selects_first_shard() -> None:
    catalogue = catalogue_from_repo_files(
        [
            "README.md",
            "gemma-4-31B-it-Q4_K_M.gguf",
            "gemma-4-31B-it-Q8_0/gemma-4-31B-it-Q8_0-00002-of-00002.gguf",
            "gemma-4-31B-it-Q8_0/gemma-4-31B-it-Q8_0-00001-of-00002.gguf",
        ]
    )
    assert set(catalogue) == {"Q8_0", "Q4_K_M"}
    assert catalogue["Q8_0"].split is True
    assert catalogue["Q8_0"].primary_remote_file.endswith("-00001-of-00002.gguf")
    assert catalogue["Q4_K_M"].split is False
