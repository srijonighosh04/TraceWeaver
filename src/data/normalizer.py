"""Entity, timestamp, and categorical normalization utilities for TraceWeaver."""

from __future__ import annotations

from typing import List, Optional, Set, Tuple
from src.data.schema import AuthOrientation, AuthType, LogonResult, LogonType


# Recognized protocol canonical map
AUTH_TYPE_MAP = {
    "kerberos": AuthType.KERBEROS.value,
    "ntlm": AuthType.NTLM.value,
    "negotiate": AuthType.NEGOTIATE.value,
    "microsoft_authentication_package_v1_0": AuthType.MICROSOFT_AUTH_PKG.value,
    "microsof~": AuthType.MICROSOFT_AUTH_PKG.value,
}

LOGON_TYPE_MAP = {
    "network": LogonType.NETWORK.value,
    "interactive": LogonType.INTERACTIVE.value,
    "remoteinteractive": LogonType.REMOTE_INTERACTIVE.value,
    "batch": LogonType.BATCH.value,
    "service": LogonType.SERVICE.value,
    "unlock": LogonType.UNLOCK.value,
    "networkcleartext": LogonType.NETWORK_CLEARTEXT.value,
    "newcredentials": LogonType.NEW_CREDENTIALS.value,
    "cachedinteractive": LogonType.CACHED_INTERACTIVE.value,
}

ORIENTATION_MAP = {
    "logon": AuthOrientation.LOGON.value,
    "logoff": AuthOrientation.LOGOFF.value,
    "tgs": AuthOrientation.TGS.value,
    "authmap": AuthOrientation.AUTHMAP.value,
}

RESULT_MAP = {
    "success": LogonResult.SUCCESS.value,
    "failure": LogonResult.FAILURE.value,
}


def normalize_computer_id(comp_str: str) -> str:
    """Normalize enterprise computer hostname.

    Ensures consistent uppercase prefix (e.g., 'c1065' -> 'C1065').
    """
    comp = comp_str.strip().upper()
    return comp if comp else "UNKNOWN_COMPUTER"


def normalize_user_id(user_str: str) -> str:
    """Normalize user account and domain identifier.

    Preserves '@DOMAIN' format and normalizes casing (e.g. 'u123@dom1' -> 'U123@DOM1').
    """
    user = user_str.strip()
    if not user:
        return "UNKNOWN_USER"
    if "@" in user:
        acct, dom = user.split("@", 1)
        return f"{acct.upper()}@{dom.upper()}"
    return user.upper()


def is_machine_account(user_str: str) -> bool:
    """Detect if an account represents a machine/service security principal.

    In Windows Active Directory, machine accounts end in '$' (e.g., 'C1234$@DOM1').
    """
    if not user_str:
        return False
    account_name = user_str.split("@")[0].strip()
    return account_name.endswith("$")


def normalize_timestamp(time_val: int | str) -> Tuple[int, int, int, int, int]:
    """Decompose raw epoch seconds into normalized temporal features.

    LANL Cyber1 starts at t=1 and spans 58 days (86,400 seconds per day).

    Returns:
        (time_seconds, day_1_indexed, hour_of_day, minute_of_day, second_of_day)
    """
    t = int(time_val)
    if t < 0:
        raise ValueError(f"Invalid negative timestamp: {t}")

    # Standardize offset to 0-based index for calendar arithmetic
    zero_indexed = max(0, t - 1)
    day = (zero_indexed // 86400) + 1
    second_of_day = zero_indexed % 86400
    hour_of_day = second_of_day // 3600
    minute_of_day = second_of_day // 60

    return t, day, hour_of_day, minute_of_day, second_of_day


def normalize_categorical(
    val: str,
    mapping: dict,
    field_name: str,
    missing_fields_list: List[str],
) -> str:
    """Normalize categorical fields and record missing value occurrences."""
    cleaned = val.strip()
    if cleaned in ("?", "", "None", "null", "UNKNOWN"):
        missing_fields_list.append(field_name)
        return "UNKNOWN"

    key = cleaned.lower()
    if key in mapping:
        return mapping[key]

    # Return sanitized title-cased value if not in standard map
    return cleaned

