from hmac import compare_digest


def access_code_matches(configured_code: str, supplied_code: str | None) -> bool:
    if not configured_code:
        return True
    return bool(supplied_code) and compare_digest(supplied_code, configured_code)
