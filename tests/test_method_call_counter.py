import unittest

from extractivelyguidedgeneration.method_call_counter import MethodCallCounter


class SampleClass:

    def method_to_test(self):
        ...


class TestMethodCallCount(unittest.TestCase):

    def setUp(self):
        self.sample_instance = SampleClass()
        self.call_counter = MethodCallCounter(self.sample_instance, 'method_to_test')

    def test_method_call_count(self):
        self.assertEqual(self.call_counter.call_count, 0)

        self.sample_instance.method_to_test()
        self.assertEqual(self.call_counter.call_count, 1)

        self.sample_instance.method_to_test()
        self.sample_instance.method_to_test()
        self.assertEqual(self.call_counter.call_count, 3)

    def test_reset_count(self):
        self.sample_instance.method_to_test()
        self.sample_instance.method_to_test()
        self.assertEqual(self.call_counter.call_count, 2)

        self.call_counter.reset_count()
        self.assertEqual(self.call_counter.call_count, 0)

    def test_restore_original(self):
        self.sample_instance.method_to_test()
        self.assertEqual(self.call_counter.call_count, 1)

        self.call_counter.restore_original()
        self.sample_instance.method_to_test()
        self.assertEqual(self.call_counter.call_count, 1)  # Count should not increase after restoring original
