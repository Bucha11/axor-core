"""Production data handed to another agent carries its own taint label."""
from axor_core.contracts.taint import TaintSource
from axor_core.taint.causal_root import CausalRoot


def test_production_is_an_untrusted_source() -> None:
    assert TaintSource("production") is TaintSource.PRODUCTION
    root = CausalRoot.external_read(TaintSource.PRODUCTION)
    assert TaintSource.PRODUCTION in root.sources
