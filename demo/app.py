"""Demo app with a planted login bug: tokens stay valid 300 minutes
instead of the 30 minutes the security policy requires."""


def is_token_valid(issued_at_min, now_min):
    """Return True if the token is still valid at now_min."""
    return now_min - issued_at_min < 300
