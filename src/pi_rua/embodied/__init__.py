"""Layer 2: Reusable embodied perception, manipulation, and guidance."""

from __future__ import annotations

from pi_rua.runtime.context.memory.contracts import (
    MemoryDomainAdapter,
    register_memory_domain_adapter,
)


def _create_manipulation_memory_adapter() -> MemoryDomainAdapter:
    from pi_rua.embodied.manipulation.memory.adapter import (
        ManipulationMemoryAdapter,
        register_manipulation_adapters,
    )

    register_manipulation_adapters()
    return ManipulationMemoryAdapter()


register_memory_domain_adapter("manipulation", _create_manipulation_memory_adapter)
