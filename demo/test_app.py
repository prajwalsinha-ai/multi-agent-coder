from app import is_token_valid


def test_token_expiry():
    assert is_token_valid(0, 29) is True
    assert is_token_valid(0, 30) is False
