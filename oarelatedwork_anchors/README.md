# OARelatedWork-anchors

Scripts that create the [OARelatedWork-anchors](https://huggingface.co/datasets/mdocekal/oarelatedwork_anchors)
dataset from the training split of [OARelatedWork](https://huggingface.co/datasets/BUT-FIT/OARelatedWork). Each
sample is a text from a paper and an anchor of 5 to 50 characters that occurs exactly once in it; the model must
copy the anchor together with about five words on each side. The dataset card on Hugging Face describes the
configurations, fields and the creation procedure.

| Script | Purpose |
|---|---|
| `create_dataset.py` | Creates one configuration (`default`, `no_longer_than_32k` or `paragraphs`). |
| `create_dataset.sh` | Creates all three configurations with the settings of the published dataset (1,200 samples each, anchors of 5 to 50 characters, seed 42). |
| `upload.py` | Uploads the created configurations to the Hugging Face Hub. |
| `create_statistics.py` | Writes the LaTeX table and figures with the input lengths and anchor positions. |
| `count_whole_input_anchors.py` | Counts samples in which the anchor covers the whole input. |

```bash
./create_dataset.sh                  # writes oarelatedwork_anchors_{default,no_longer_than_32k,paragraphs}.jsonl here
python upload.py --repo-id <user>/<dataset>
python create_statistics.py          # reads the jsonl files created above
python count_whole_input_anchors.py
```

The experiments load the published dataset directly from the Hugging Face Hub, so these scripts are needed only to
recreate it.
