"""Mirror TIGER results and the append-only experiment document using sealed SSH reads."""
from __future__ import annotations

import mirror_amazon_sasrec_rerank_v2_results as mirror

# This changes only globals of this process's imported module; neither its source
# nor the separately running SASRec result-mirror process is modified.
mirror.OLD = 'amazon_sasrec_decider_rerank_v2_20261013'
mirror.NEW = 'amazon_tiger_decider_rerank_20261014'


if __name__ == '__main__':
    mirror.main()
