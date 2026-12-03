"""Pure shared protocol for selecting 20% of eligible user sequences."""
import hashlib
import math


def history_bin(n):
    if n < 1:
        raise ValueError("An eligible sequence needs strict earlier history")
    for stop, label in [(1, "1"), (4, "2-4"), (9, "5-9"), (19, "10-19"),
                        (49, "20-49"), (99, "50-99")]:
        if n <= stop:
            return label
    return "100+"


def stratum_key(rating, n_history):
    if isinstance(rating, bool) or not isinstance(rating, (int, float)) or not math.isfinite(rating):
        raise ValueError("Expected a finite numeric rating from the observed source scale")
    return f"{format(rating, 'g')}|{history_bin(n_history)}"


def allocate_quotas(counts):
    """Hamilton quotas: exactly floor(N / 5), proportional to natural strata."""
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("Stratum sizes must be nonnegative integers")
    total = sum(counts.values()) // 5
    quotas = {key: n // 5 for key, n in counts.items()}
    remainder = total - sum(quotas.values())
    for key in sorted(counts, key=lambda k: (-(counts[k] % 5), k))[:remainder]:
        quotas[key] += 1
    assert sum(quotas.values()) == total
    assert all(quotas[k] <= counts[k] for k in counts)
    return quotas


def proportional_quotas(counts, total):
    """Hamilton allocation within one rating while preserving length mix."""
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("Stratum sizes must be nonnegative integers")
    available = sum(counts.values())
    if type(total) is not int or total < 0 or total > available:
        raise ValueError("Requested quota is outside available population")
    if not available:
        return {k: 0 for k in counts}
    quotas = {key: n * total // available for key, n in counts.items()}
    remaining = total - sum(quotas.values())
    for key in sorted(counts, key=lambda k: (-(counts[k] * total % available), k))[:remaining]:
        quotas[key] += 1
    assert sum(quotas.values()) == total
    return quotas


def balanced_plan(rating_counts):
    """Describe feasibility; never silently cap or oversample scarce ratings."""
    if not rating_counts or any(type(n) is not int or n < 0 for n in rating_counts.values()):
        raise ValueError("Need a nonempty observed rating scale and integer capacities")
    eligible = sum(rating_counts.values())
    desired = eligible // 5
    per_rating = desired // len(rating_counts)
    smallest = min(rating_counts.values())
    return dict(eligible_users=eligible, observed_rating_classes=len(rating_counts),
                requested_twenty_percent_count=desired,
                requested_per_rating=per_rating,
                requested_balanced_count=per_rating * len(rating_counts),
                rounding_reduction=desired - per_rating * len(rating_counts),
                feasible=smallest >= per_rating,
                maximum_balanced_count=smallest * len(rating_counts),
                maximum_per_rating=smallest,
                limiting_ratings=[k for k, n in rating_counts.items() if n == smallest])


def selection_hash(seed, domain, user_id):
    return hashlib.sha256(f"{seed}\0{domain}\0{user_id}".encode("utf-8")).hexdigest()
