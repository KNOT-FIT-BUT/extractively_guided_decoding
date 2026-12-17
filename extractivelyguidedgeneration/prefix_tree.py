class PrefixTreeNode:
    def __init__(self, parent: 'PrefixTreeNode | None',
                 children: dict[int, 'PrefixTreeNode'],
                 finished: list[int],
                 length: int = 0):
        """
        A node in the Prefix Tree.

        :param parent: The parent node of this node.
        :param children: A dictionary mapping characters to child PrefixTreeNodes.
        :param finished: A list of tokens that finish at this node.
        :param length: The length of the prefix represented by this node.
        """
        self.parent = parent
        self.children = children
        self.finished = finished
        self.length = length


class PrefixTree:
    """
    A Prefix Tree (also known as a prefix tree) for storing and reTreeving tokens based on their prefixes.
    """
    def __init__(self, tokens: list[tuple[bytes, int]] | None = None):
        """
        Initialize the Prefix Tree.

        :param tokens: An optional list of (token, token_id) tuples to initialize the tree with.
        """

        self.root = PrefixTreeNode(
            parent=None,
            children={},
            finished=[],
            length=0
        )
        self.token_count = 0

        if tokens is not None:
            for token, token_id in tokens:
                self.insert(token, token_id)

    def insert(self, token: bytes, token_id: int):
        """
        Insert a token into the Prefix Tree.

        :param token: The token to insert (as bytes).
        :param token_id: The ID of the token.
        """
        node = self.root
        for byte in token:
            if byte not in node.children:
                node.children[byte] = PrefixTreeNode(
                    parent=node,
                    children={},
                    finished=[],
                    length=node.length + 1
                )
            node = node.children[byte]

        if token_id not in node.finished:
            node.finished.append(token_id)
            self.token_count += 1

    def get_node(self, prefix: bytes) -> PrefixTreeNode | None:
        """
        Get the node corresponding to a given prefix.

        :param prefix: The prefix to search for (as bytes).
        :return: The PrefixTreeNode corresponding to the prefix, or None if not found.
        """
        node = self.root
        for byte in prefix:
            if byte not in node.children:
                return None
            node = node.children[byte]
        return node
