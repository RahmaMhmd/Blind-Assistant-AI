from src.contracts import contract_version
def test_contract_version_is_1_2_0():
    assert contract_version() == "1.2.0"
