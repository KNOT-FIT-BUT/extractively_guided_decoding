import functools


class MethodCallCounter:
    """
    A utility class to count the number of times a method of an object is called.
    """
    def __init__(self, obj: object, method_name: str):
        """
        Initialize the MethodCallCounter.

        :param obj: The object whose method is to be counted.
        :param method_name: The name of the method to be counted.
        """
        self._obj = obj
        self._method_name = method_name
        self.call_count = 0
        self._original_method = getattr(obj, method_name)
        self._wrap_method()

    def _wrap_method(self):
        """
        Wrap the original method to count calls.

        The wrapper is created with functools.wraps so that it keeps the signature of
        the wrapped method. Transformers decides whether a model supports generation
        keyword arguments by inspecting the signature of model.forward (see
        GenerationMixin._supports_logits_to_keep), so a bare (*args, **kwargs) wrapper
        makes it fall back to computing the logits for every prompt position instead of
        just the last one, which needs seq_len x vocab_size extra memory and OOMs on
        long prompts.
        """
        original_method = self._original_method

        @functools.wraps(original_method)
        def wrapped_method(*args, **kwargs):
            self.call_count += 1
            return original_method(*args, **kwargs)
        setattr(self._obj, self._method_name, wrapped_method)

    def reset_count(self):
        """
        Reset the call count to zero.
        """
        self.call_count = 0

    def restore_original(self):
        """
        Restore the original method of the object.
        """
        setattr(self._obj, self._method_name, self._original_method)
