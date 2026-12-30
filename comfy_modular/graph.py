"""ComfyGraph: programmatic API graph builder with bypass() and validation."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .context import CONTRACT_NODE_IDS, is_node_link


class GraphValidationError(ValueError):
    """Raised when a compiled ComfyGraph fails structural or contract checks."""

    def __init__(self, errors: List[str]) -> None:
        self.errors = errors
        super().__init__("ComfyGraph validation failed:\n- " + "\n- ".join(errors))


def _normalize_input_value(value: Any) -> Any:
    """Convert (node_id, slot) NodeRef tuples into JSON-friendly [node_id, slot] lists."""
    if isinstance(value, tuple) and is_node_link(value):
        return [value[0], value[1]]
    return copy.deepcopy(value)


@dataclass
class GraphNode:
    """Internal representation of a single ComfyUI node."""

    node_id: str
    class_type: str
    inputs: Dict[str, Any] = field(default_factory=dict)
    title: Optional[str] = None
    group: Optional[str] = None

    def to_api_entry(self) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "class_type": self.class_type,
            "inputs": copy.deepcopy(self.inputs),
        }
        entry["_meta"] = {"title": self.title or self.class_type}
        return entry


class ComfyGraph:
    """Mutable DAG representing a ComfyUI API prompt workflow."""

    def __init__(self) -> None:
        self._nodes: Dict[str, GraphNode] = {}

    @property
    def nodes(self) -> Dict[str, GraphNode]:
        return self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node_id: str) -> bool:
        return node_id in self._nodes

    def has(self, node_id: str) -> bool:
        return node_id in self._nodes

    def get(self, node_id: str) -> GraphNode:
        if node_id not in self._nodes:
            raise KeyError(f"Node '{node_id}' does not exist in ComfyGraph.")
        return self._nodes[node_id]

    def add(
        self,
        node_id: str,
        class_type: str,
        *,
        title: Optional[str] = None,
        group: Optional[str] = None,
        overwrite: bool = False,
        **inputs: Any,
    ) -> str:
        """Add a node to the graph and return its node_id."""
        if not node_id or not isinstance(node_id, str):
            raise ValueError("node_id must be a non-empty string.")
        if not class_type or not isinstance(class_type, str):
            raise ValueError("class_type must be a non-empty string.")
        if node_id in self._nodes and not overwrite:
            raise ValueError(f"Duplicate node_id '{node_id}'. Pass overwrite=True to replace.")

        normalized_inputs = {
            k: _normalize_input_value(v)
            for k, v in inputs.items()
            if v is not None
        }
        self._nodes[node_id] = GraphNode(
            node_id=node_id,
            class_type=class_type,
            inputs=normalized_inputs,
            title=title,
            group=group,
        )
        return node_id

    def set_input(self, node_id: str, input_name: str, value: Any) -> None:
        """Set or overwrite a single input on an existing node (supports dotted keys)."""
        node = self.get(node_id)
        if value is None:
            node.inputs.pop(input_name, None)
        else:
            node.inputs[input_name] = _normalize_input_value(value)

    def remove(self, node_id: str) -> None:
        """Delete a node directly without rewiring consumers."""
        self._nodes.pop(node_id, None)

    def bypass(
        self,
        node_id: str,
        input_port: str = "model",
        output_slot: int = 0,
    ) -> None:
        """Remove a pass-through node and rewire all its consumers to its upstream input.

        Inspired by minimax-h3-colab's bypass() pattern for clean template pruning.
        """
        node = self.get(node_id)
        if input_port not in node.inputs:
            raise KeyError(
                f"Cannot bypass node '{node_id}': input port '{input_port}' not found."
            )
        upstream = node.inputs[input_port]
        if not is_node_link(upstream):
            raise ValueError(
                f"Cannot bypass node '{node_id}': input '{input_port}' is not a node link ({upstream!r})."
            )

        target_ref = [node_id, output_slot]
        upstream_ref = [upstream[0], upstream[1]]

        for other_id, other_node in self._nodes.items():
            if other_id == node_id:
                continue
            for key, val in list(other_node.inputs.items()):
                if val == target_ref:
                    other_node.inputs[key] = list(upstream_ref)

        del self._nodes[node_id]

    @classmethod
    def from_api_dict(cls, api_dict: Dict[str, Dict[str, Any]]) -> "ComfyGraph":
        """Load an existing ComfyUI API prompt JSON dictionary into a ComfyGraph."""
        graph = cls()
        for node_id, payload in api_dict.items():
            if not isinstance(payload, dict) or "class_type" not in payload:
                raise ValueError(f"Invalid API node entry for '{node_id}'.")
            meta = payload.get("_meta") or {}
            node = GraphNode(
                node_id=str(node_id),
                class_type=str(payload["class_type"]),
                inputs=copy.deepcopy(payload.get("inputs") or {}),
                title=meta.get("title"),
            )
            graph._nodes[node.node_id] = node
        return graph

    def to_api_dict(self) -> Dict[str, Dict[str, Any]]:
        """Serialize to standard ComfyUI /prompt API format."""
        return {nid: node.to_api_entry() for nid, node in self._nodes.items()}

    def dependencies(self, node_id: str) -> List[Tuple[str, str, int]]:
        """Return list of (input_key, src_node_id, src_slot) links consumed by node_id."""
        node = self.get(node_id)
        deps: List[Tuple[str, str, int]] = []
        for key, val in node.inputs.items():
            if is_node_link(val):
                deps.append((key, val[0], val[1]))
        return deps

    def topological_order(self) -> List[str]:
        """Return node IDs in deterministic topological order, or raise GraphValidationError on cycles."""
        in_degree: Dict[str, int] = {nid: 0 for nid in self._nodes}
        outgoing: Dict[str, List[str]] = {nid: [] for nid in self._nodes}

        for nid, node in self._nodes.items():
            seen_parents: Set[str] = set()
            for _, val in node.inputs.items():
                if is_node_link(val):
                    src = val[0]
                    if src in self._nodes and src not in seen_parents:
                        seen_parents.add(src)
                        outgoing[src].append(nid)
                        in_degree[nid] += 1

        queue: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
        order: List[str] = []

        while queue:
            cur = queue.popleft()
            order.append(cur)
            for nxt in outgoing[cur]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(order) != len(self._nodes):
            cyclic = [nid for nid, deg in in_degree.items() if deg > 0]
            raise GraphValidationError([f"Cycle detected involving nodes: {', '.join(cyclic)}"])

        return order

    def validate(
        self,
        required_ids: Iterable[str] = CONTRACT_NODE_IDS,
    ) -> List[str]:
        """Validate graph structure, dangling references, contract IDs, and acyclicity."""
        errors: List[str] = []

        if not self._nodes:
            errors.append("Graph contains no nodes.")
            return errors

        for req_id in required_ids:
            if req_id not in self._nodes:
                errors.append(f"Missing required contract node '{req_id}'.")

        for nid, node in self._nodes.items():
            for input_name, val in node.inputs.items():
                if isinstance(val, (list, tuple)) and len(val) == 2 and isinstance(val[0], str):
                    src_id, slot = val[0], val[1]
                    if not isinstance(slot, int) or isinstance(slot, bool) or slot < 0:
                        errors.append(
                            f"Node '{nid}' input '{input_name}' has invalid slot index: {slot!r}."
                        )
                    elif src_id == nid:
                        errors.append(
                            f"Node '{nid}' input '{input_name}' forms a self-loop."
                        )
                    elif src_id not in self._nodes:
                        errors.append(
                            f"Node '{nid}' input '{input_name}' points to missing node '{src_id}'."
                        )

        if not errors:
            try:
                self.topological_order()
            except GraphValidationError as exc:
                errors.extend(exc.errors)

        return errors

    def assert_valid(self, required_ids: Iterable[str] = CONTRACT_NODE_IDS) -> None:
        """Raise GraphValidationError if any structural or contract check fails."""
        errors = self.validate(required_ids=required_ids)
        if errors:
            raise GraphValidationError(errors)
