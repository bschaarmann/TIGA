# Benchmark data

Benchmark data is not distributed in this repository. Both `dataset/raw/` and `dataset/processed/` are generated locally and excluded from Git. This avoids relicensing third-party material while keeping acquisition and transformation reproducible.

Prepare and validate the data from the repository root:

```bash
uv run tiga prepare-data --config configs/reproduction.toml
uv run tiga validate-data --config configs/reproduction.toml
```

Downloads are written atomically and accepted only when their SHA-256 matches the source manifest in `src/tiga/data/sources.py`. A matching cached file can be used offline. Tar archives are extracted through a path-safe staging directory.

## Expected datasets

| Benchmark | Pinned upstream source | Source SHA-256 | Records | Prepared SHA-256 |
| --- | --- | --- | ---: | --- |
| WordNet | [Chain-of-Layer `test.json`](https://raw.githubusercontent.com/QingkaiZeng/Chain-of-Layer/d4ddce923ef72f3fd613de33f1f69458dfd44cfa/dataset/processed/wordnet/test.json) | `f8ccbfd505005b7ae7abbfeab1d4a5d62a1c1a9b8f46a3ce8d3df3fdcecb7625` | 114 | `ce6033d5c67f3a4c108af1ec54aba586f06b80f8b4e338c06a40c8bca7fdaeff` |
| DBLP | [Chain-of-Layer `test.json`](https://raw.githubusercontent.com/QingkaiZeng/Chain-of-Layer/d4ddce923ef72f3fd613de33f1f69458dfd44cfa/dataset/processed/dblp/test.json) | `a1e4289476be4bf88240aa106d848024aa70e32a48ae9480677eae3a84a6f81d` | 5 | `ad0d68e42649bb332472e8a5ebff0013f0f21c1776c2a578b72d11739771ced0` |
| SemEval-2016 Task 13 | [TExEval-2 test archive](https://alt.qcri.org/semeval2016/task13/data/uploads/texeval-2_testdata_1.2.tar.gz) | `c8b9c5759783252b1c4c069e838eaf48d4fe59a761aa591b2555ad95e599e964` | 18 | `a854352d7fee39f813c6821f6b78b7e56d4aba97ef27aef540d1dcab4270a65c` |
| Google Product mini | [2015-02-19 archived taxonomy](https://web.archive.org/web/20150611104220id_/http://www.google.com:80/basepages/producttype/taxonomy-with-ids.en-US.txt) | `9f24052ec2f7b97ae0068c403b4c436e21f6c1e06935baeda6ccf13bd41787c6` | 10 | `81968bd06820fd29f09c1e0bb9010f2ca779a33c13793ae7272284851e2a9a3f` |

Prepared files use the canonical path `dataset/processed/<benchmark>/test.json`. Despite the `.json` suffix, the format is JSON Lines with one validated object per line:

```json
{"root":"root term","entity_list":["root term","child"],"relation_list":[["root term","child"]]}
```

Relations are directed from parent to child. Validation rejects duplicate entities or edges, self-relations, missing endpoints, and entities unreachable from the root.

## Transformations

- WordNet and DBLP are loaded from the exact Chain-of-Layer files and serialized into the canonical compact representation.
- SemEval uses the English TExEval-2 gold taxonomies and the entity-size and disjointness settings in `configs/reproduction.toml`.
- Google Product mini reads taxonomy version `2015-02-19` and extracts the ten configured roots. The current Google taxonomy is a different version and is not a substitute for this snapshot.

## Rights and provenance

The repository's MIT license applies only to original TIGA code and documentation. It does not apply to any downloaded data.

- The [Chain-of-Layer repository](https://github.com/QingkaiZeng/Chain-of-Layer) declares an MIT license. Its WordNet and DBLP files may still contain or derive from material governed by original dataset terms; consult the upstream project and original data providers.
- The SemEval task page makes the test archive available and requests citation of the task paper. No separate data license was found in the archive or on the task page. Users are responsible for confirming that their intended use is permitted.
- No redistribution license is asserted here for the Google Product Taxonomy. The preparation command downloads a historical snapshot for local research use; it is not committed or sublicensed by TIGA.

## SemEval citation

The SemEval-2016 Task 13 page asks users to cite:

```bibtex
@inproceedings{task13semeval2016,
	title={Semeval-2016 task 13: Taxonomy Extraction Evaluation (TExEval-2)},
	author={Bordea, Georgeta and Lefever, Els and Buitelaar, Paul},
	booktitle={Proceedings of the 10th International Workshop on Semantic Evaluation},
	year={2016},
	organization={Association for Computational Linguistics}
}
```

Semeval: https://alt.qcri.org/semeval2016/task13/

