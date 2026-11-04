import numpy as np

from transport.network import Network, check_tree, upstream_nodes


def _with_extra_link(net, up, down):
    i = net.node_index
    return Network(
        nodes=net.nodes, links=net.links + [f"{up}-{down}"],
        link_up=list(net.link_up) + [i[up]], link_down=list(net.link_down) + [i[down]],
        length=list(net.length) + [100.0], t=net.t,
        v=np.vstack([net.v, net.v[:1]]), Q=np.vstack([net.Q, net.Q[:1]]), lateral=net.lateral,
    )


def test_tree_passes(tree):
    assert check_tree(tree, "o") == []


def test_flow_split_reported(tree):
    problems = check_tree(_with_extra_link(tree, "c", "e"), "o")
    assert any("flow split at c" in p for p in problems)


def test_outlet_with_outgoing_link_reported(tree):
    problems = check_tree(_with_extra_link(tree, "o", "a"), "o")
    assert any("outlet o" in p for p in problems)


def test_upstream_nodes(tree):
    names = [tree.nodes[i] for i in upstream_nodes(tree, "c")]
    assert names == ["a", "b", "c"]
