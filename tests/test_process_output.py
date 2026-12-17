import unittest

from transformers import AutoTokenizer

from extractivelyguidedgeneration.process_output import OutputProcessor


class TestOutputProcessorNoThinking(unittest.TestCase):
    def setUp(self):
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
        self.processor = OutputProcessor(self.tokenizer)

    def test_process_output(self):
        txt = "This is a response without thinking."
        output = self.tokenizer(txt, return_tensors="pt")["input_ids"]

        decoded_texts_special, response_texts, thinking = self.processor(output)

        self.assertEqual(decoded_texts_special, "<|begin_of_text|>This is a response without thinking.")
        self.assertEqual(response_texts, txt)
        self.assertEqual(thinking, None)


class TestOutputProcessorGPTOSS(unittest.TestCase):
    def setUp(self):
        self.tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
        self.processor = OutputProcessor(self.tokenizer)

    def test_process_output(self):
        txt = """<|start|>assistant<|channel|>analysis<|message|>
User asked for 2 + 2. Simple arithmetic.
2 + 2 = 4.
<|end|><|start|>assistant<|channel|>final<|message|>4<|end|>"""
        output = self.tokenizer(txt, return_tensors="pt")["input_ids"]

        decoded_texts_special, response_texts, thinking = self.processor(output)

        self.assertEqual(decoded_texts_special, txt)
        self.assertEqual(response_texts, "4")
        self.assertEqual(thinking, "\nUser asked for 2 + 2. Simple arithmetic.\n2 + 2 = 4.\n")

    def test_process_output_cut_in_message_body(self):
        """max_new_tokens may end generation inside the reasoning; harmony parses that on its own."""
        txt = "<|start|>assistant<|channel|>analysis<|message|>User asked for 2 + 2. Simple ari"
        output = self.tokenizer(txt, return_tensors="pt")["input_ids"]

        _, response_texts, thinking = self.processor(output)

        self.assertEqual(response_texts, "")
        self.assertEqual(thinking, "User asked for 2 + 2. Simple ari")

    def test_process_output_cut_in_message_header(self):
        """
        A generation cut inside the header that opens the final message is a hard
        harmony parse error; the incomplete message must be dropped and the
        reasoning that was already finished kept.
        """
        for cut_header in ("<|start|>", "<|start|>assistant", "<|start|>assistant<|channel|>",
                           "<|start|>assistant<|channel|>fin"):
            with self.subTest(cut_header=cut_header):
                txt = "<|start|>assistant<|channel|>analysis<|message|>2 + 2 = 4.<|end|>" + cut_header
                output = self.tokenizer(txt, return_tensors="pt")["input_ids"]

                _, response_texts, thinking = self.processor(output)

                self.assertEqual(response_texts, "")
                self.assertEqual(thinking, "2 + 2 = 4.")

    def test_process_output_cut_before_first_message_completed(self):
        """Nothing was completed, so nothing can be recovered - but it must not raise."""
        txt = "<|start|>assistant<|channel|>analy"
        output = self.tokenizer(txt, return_tensors="pt")["input_ids"]

        _, response_texts, thinking = self.processor(output)

        self.assertEqual(response_texts, "")
        self.assertEqual(thinking, None)


class TestOutputProcessorQwen(unittest.TestCase):
    def setUp(self):
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
        self.processor = OutputProcessor(self.tokenizer)

    def test_process_output(self):
        txt = "<think>\nSo the final output should be just one line: PER,Rolando.\n</think>\n\nPER,Rolando<|im_end|>"
        output = self.tokenizer(txt, return_tensors="pt")["input_ids"]

        decoded_texts_special, response_texts, thinking = self.processor(output)

        self.assertEqual(decoded_texts_special, txt)
        self.assertEqual(response_texts, "PER,Rolando")
        self.assertEqual(thinking, "So the final output should be just one line: PER,Rolando.")


class TestOutputProcessorGemma(unittest.TestCase):
    def setUp(self):
        self.tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-31B-it")
        self.processor = OutputProcessor(self.tokenizer)

    def test_process_output(self):
        # Gemma 4 wraps reasoning as "<|channel>thought\n" + reasoning + "\n<channel|>",
        # followed by the final response.
        txt = "<|channel>thought\nUser asked for 2 + 2. Simple arithmetic.\n2 + 2 = 4.\n<channel|>4"
        output = self.tokenizer(txt, return_tensors="pt")["input_ids"]

        decoded_texts_special, response_texts, thinking = self.processor(output)

        self.assertEqual(decoded_texts_special, txt)
        self.assertEqual(response_texts, "4")
        self.assertEqual(thinking, "User asked for 2 + 2. Simple arithmetic.\n2 + 2 = 4.")

    def test_process_output_without_reasoning(self):
        """When reasoning is disabled the opening channel token is absent and everything is response."""
        txt = "4"
        output = self.tokenizer(txt, return_tensors="pt")["input_ids"]

        decoded_texts_special, response_texts, thinking = self.processor(output)

        self.assertEqual(decoded_texts_special, txt)
        self.assertEqual(response_texts, "4")
        # No reasoning tokens were collected; the empty thinking string is
        # stripped, "thought" prefix removed (no-op), and stripped again -> "".
        self.assertEqual(thinking, "")
