import ast
import unittest
from pathlib import Path

import jinja2

import extractivelyguidedgeneration.utils as utils_module
from extractivelyguidedgeneration.utils import TokenBudgetTruncate

OARELATEDWORK_DIR = Path(utils_module.__file__).parent / "experiments" / "oarelatedwork"
PROMPT_SCRIPT = OARELATEDWORK_DIR / "oa_related_work.py"
DATASET_PROMPT_TEMPLATE = OARELATEDWORK_DIR / "dataset" / "related_work_prompt.jinja2"


def read_script_prompt_template() -> str:
    """
    Reads the PROMPT_TEMPLATE constant out of the oa_related_work.py source.

    The module itself is not imported on purpose, as that would pull in the whole generation
    stack (torch, transformers model classes, guidance) just to get a string constant.

    :return: The inlined prompt template.
    """
    module = ast.parse(PROMPT_SCRIPT.read_text(encoding="utf-8"))
    for node in module.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PROMPT_TEMPLATE":
                    return node.value.value

    raise AssertionError(f"PROMPT_TEMPLATE not found in {PROMPT_SCRIPT}")


class CharTokenizer:
    """
    Tokenizer surrogate with one token per character, so that a token budget is directly readable
    as a character budget in the assertions.
    """

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(t) for t in tokens)


class TestOARelatedWorkPromptTemplate(unittest.TestCase):
    """
    Tests of the prompt template inlined in oa_related_work.py, which uses the truncate filter to
    truncate the target paper and the cited papers by parts.
    """

    ITEM = {
        "title": "Extractively Guided Decoding",
        "authors": ["First Author", "Second Author"],
        "year": 2026,
        "abstract": "An abstract.",
        "hierarchy": "target paper body " * 20,
        "referenced": [
            {"title": "Ref 1", "id": "1", "authors": ["A Author"], "year": 2001, "hierarchy": "aaa"},
            {"title": "Ref 2", "id": "2", "authors": ["B Author"], "year": 2002, "hierarchy": "b" * 50},
            {"title": "Ref 3", "id": "3", "authors": [], "year": 2003, "hierarchy": "c" * 200},
        ],
    }

    @classmethod
    def setUpClass(cls):
        cls.template_str = read_script_prompt_template()

    def setUp(self):
        env = jinja2.Environment()
        env.filters["truncate"] = TokenBudgetTruncate({"dummy": CharTokenizer()})
        self.template = env.from_string(self.template_str)

        # The canonical dataset template the inlined one is kept in sync with (it has no truncation).
        self.dataset_template = jinja2.Environment().from_string(
            DATASET_PROMPT_TEMPLATE.read_text(encoding="utf-8"))

    def render(self, item=None, **truncation_vars):
        variables = {
            "truncate_tokenizer": "dummy",
            "truncate_direction": "right",
            "truncate_backend": "transformers",
            "target_paper_tokens": None,
            "cited_papers_tokens": None,
        }
        variables.update(truncation_vars)
        return self.template.render(**(self.ITEM if item is None else item), structured=False,
                                    rw_words_count=100, **variables).strip()

    def test_same_as_dataset_template_without_budgets(self):
        # Truncation must be opt-in only, the rendered prompt must otherwise stay byte-identical to
        # the canonical dataset prompt.
        for structured in (False, True):
            for referenced in (self.ITEM["referenced"], []):
                with self.subTest(structured=structured, references=len(referenced)):
                    item = dict(self.ITEM, referenced=referenced)
                    variables = {
                        "truncate_tokenizer": "dummy",
                        "truncate_direction": "right",
                        "truncate_backend": "transformers",
                        "target_paper_tokens": None,
                        "cited_papers_tokens": None,
                    }
                    self.assertEqual(
                        self.template.render(**item, structured=structured, rw_words_count=100,
                                             **variables).strip(),
                        self.dataset_template.render(**item, structured=structured,
                                                     rw_words_count=100).strip()
                    )

    def test_target_paper_is_truncated(self):
        rendered = self.render(target_paper_tokens=10)
        self.assertIn("# Paper Body Context\n" + self.ITEM["hierarchy"][:10] + "\n", rendered)
        # The cited papers have their own budget, this one must not touch them.
        self.assertIn(self.ITEM["referenced"][2]["hierarchy"], rendered)

    def test_cited_papers_share_their_budget(self):
        # Budget 60 for contexts of lengths 3, 50 and 200: the shortest one needs just 3, so the
        # remaining 57 are split between the two longer ones.
        rendered = self.render(cited_papers_tokens=60)
        self.assertIn("Context:\naaa\n", rendered)
        self.assertIn("Context:\n" + "b" * 28 + "\n", rendered)
        self.assertTrue(rendered.endswith("Context:\n" + "c" * 29), rendered[-60:])
        # The target paper has its own budget, this one must not touch it.
        self.assertIn(self.ITEM["hierarchy"].strip(), rendered)

    def test_truncation_by_parts(self):
        rendered = self.render(target_paper_tokens=10, cited_papers_tokens=60)
        self.assertIn("# Paper Body Context\n" + self.ITEM["hierarchy"][:10] + "\n", rendered)
        self.assertIn("Context:\n" + "b" * 28 + "\n", rendered)
        self.assertTrue(rendered.endswith("Context:\n" + "c" * 29), rendered[-60:])

    def test_reference_metadata_is_kept(self):
        rendered = self.render(cited_papers_tokens=6)
        for ref in self.ITEM["referenced"]:
            self.assertIn(f"## Reference: {ref['title']}\nId: {ref['id']}\n", rendered)
        self.assertIn("Authors: A Author\n", rendered)
        self.assertIn("Authors: Unknown\n", rendered)

    def test_direction_left(self):
        rendered = self.render(target_paper_tokens=10, truncate_direction="left")
        self.assertIn("# Paper Body Context\n" + self.ITEM["hierarchy"][-10:] + "\n", rendered)

if __name__ == '__main__':
    unittest.main()
