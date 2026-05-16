from typing import TypeVar, Union

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
from flax.struct import field

T = TypeVar("T")
TCustomPyTree = TypeVar("TCustomPyTree", bound="CustomPyTree")


@jdc.pytree_dataclass
class CustomPyTree:
    def replace(self: TCustomPyTree, **kwargs) -> TCustomPyTree:
        return jdc.replace(self, **kwargs)


def tree_select(predicate, true_tree: T, false_tree: T) -> T:
    return jax.tree.map(
        lambda leave_a, leave_b: jax.lax.select(predicate, leave_a, leave_b),
        true_tree,
        false_tree,
    )


def field_jnp(container):
    """Dataclass field factory returning a fresh ``jnp.array`` per instance."""
    return field(default_factory=lambda: jnp.array(container))


def pytree_get_item(pytree: T, idx: Union[int, tuple, None]) -> T:
    return jax.tree.map(lambda leave: leave[idx], pytree)
