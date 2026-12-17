from unittest import TestCase

from extractivelyguidedgeneration.prefix_tree import PrefixTree


class TestPrefixTree(TestCase):

    def test_prefix_tree_basic(self):
        pt = PrefixTree()
        pt.insert(b'hello', 1)
        pt.insert(b'hey', 2)
        pt.insert(b'helicopter', 3)

        node = pt.root
        self.assertEqual(node.length, 0)
        self.assertIn(ord('h'), node.children)
        node = node.children[ord('h')]
        self.assertEqual(node.length, 1)
        self.assertIn(ord('e'), node.children)
        node = node.children[ord('e')]
        self.assertEqual(node.length, 2)
        self.assertIn(ord('l'), node.children)
        self.assertIn(ord('y'), node.children)

        node_l = node.children[ord('l')]
        self.assertEqual(node_l.length, 3)
        node_l = node_l.children[ord('l')]
        self.assertEqual(node_l.length, 4)
        node_o = node_l.children[ord('o')]
        self.assertEqual(node_o.length, 5)
        self.assertIn(1, node_o.finished)  # 'hello' finishes here

        node_y = node.children[ord('y')]
        self.assertEqual(node_y.length, 3)
        self.assertIn(2, node_y.finished)  # 'hey' finishes here

