"""Compare supplier and receipt clocks without rewriting either timestamp."""

from datetime import datetime, timedelta

# Keep aligned with the product publication RPCs in 2026_12_11_06_product_clock_skew.sql.
RECEIPT_CLOCK_SKEW = timedelta(seconds=5)


def within_receipt_time(observed: datetime, received: datetime) -> bool:
    """Allow bounded skew between independent clocks, not between supplier facts."""
    return observed <= received + RECEIPT_CLOCK_SKEW
