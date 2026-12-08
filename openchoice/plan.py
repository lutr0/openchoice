"""Exact token-ID shared-prefix planning for one request's scoring branches.

Every branch (one rendered prompt per question view) is a token-ID sequence.
The planner decodes their longest common prefix once and forks the remainder
as per-branch suffixes. There is no 512-token floor or microbatch rounding:
the prefix is the exact LCP, capped one token short of the shortest branch so
every suffix still ends at a scored tip.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SharedPrefixPlan:
    prefix: tuple[int, ...]
    suffixes: tuple[tuple[int, ...], ...]
    # Each wave lists branch indices decoded together as parallel sequences.
    waves: tuple[tuple[int, ...], ...]

    @property
    def unique_prefix_tokens(self) -> int:
        return len(self.prefix)

    @property
    def suffix_tokens(self) -> int:
        return sum(len(suffix) for suffix in self.suffixes)

    @property
    def total_tokens(self) -> int:
        """Tokens actually decoded: the prefix once plus every suffix."""
        return self.unique_prefix_tokens + self.suffix_tokens

    @property
    def naive_tokens(self) -> int:
        """Tokens a branch-by-branch evaluation would have decoded."""
        return len(self.suffixes) * len(self.prefix) + self.suffix_tokens


def longest_common_prefix(sequences) -> int:
    """Length of the exact token-ID LCP of all sequences (0 for none)."""
    sequences = [list(sequence) for sequence in sequences]
    if not sequences:
        return 0
    first, length = sequences[0], min(len(sequence) for sequence in sequences)
    for other in sequences[1:]:
        index = 0
        while index < length and first[index] == other[index]:
            index += 1
        length = index
        if not length:
            break
    return length


def plan_shared_prefix(sequences, *, n_ctx=16384, n_seq_max=32, n_ubatch=512,
                       prefix_causal=True, suffix_causal=True, max_prefix=None):
    """Split branches into one shared prefix plus suffixes and decode waves.

    ``n_ctx`` bounds prefix plus all suffixes alive in one wave (a unified KV
    cache). ``n_seq_max - 1`` branches run per wave because sequence 0 holds the
    prefix. A non-causal prefix must fit one microbatch, as must each
    non-causal suffix, so their attention is genuinely bidirectional.
    Raises ``ValueError`` when a branch cannot be scheduled at all.
    """
    branches = [tuple(int(token) for token in sequence) for sequence in sequences]
    if not branches:
        raise ValueError("No branches to plan")
    if any(not branch for branch in branches):
        raise ValueError("Every branch needs at least one token")
    shared = min(longest_common_prefix(branches), min(map(len, branches)) - 1)
    if not prefix_causal:
        shared = min(shared, n_ubatch)
    if max_prefix is not None:
        shared = min(shared, max_prefix)
    shared = max(shared, 0)
    prefix = branches[0][:shared]
    suffixes = tuple(branch[shared:] for branch in branches)
    room = n_ctx - shared
    if room <= 0:
        raise ValueError("Shared prefix exceeds the context window")
    wave_max = max(1, n_seq_max - 1)
    waves, current, cells = [], [], 0
    for index, suffix in enumerate(suffixes):
        if len(suffix) > room:
            raise ValueError("Branch exceeds the context window")
        if not suffix_causal and len(suffix) > n_ubatch:
            raise ValueError("Non-causal suffix exceeds one microbatch")
        if current and (len(current) >= wave_max or cells + len(suffix) > room):
            waves.append(tuple(current))
            current, cells = [], 0
        current.append(index)
        cells += len(suffix)
    if current:
        waves.append(tuple(current))
    return SharedPrefixPlan(prefix, suffixes, tuple(waves))
