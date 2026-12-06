"""Scene clusters retain their QA sizes. Scores are QA-weighted within each draw."""
from .common import check,objhash,QA
from .prediction_schema import qa_index

def paired(cells,weights,*,fixture_only=False):
    import numpy as np
    from collections import Counter
    check(len(weights)==len(cells)>0 and all(v in (-1,1) for v in weights),"BAD_CONTRAST")
    scenes=sorted(cells[0])
    check(scenes and all(sorted(c)==scenes for c in cells),"INCOMPLETE_SCENES")
    table=np.array([[c[s] for s in scenes] for c in cells])
    check(table.shape==(len(weights),len(scenes),3) and table.dtype.kind in "iu","INVALID_CELLS")
    n=table[0,:,0]
    check(np.all(n>0) and np.all(n==table[:,:,0]) and np.all(table[:,:,1]>=0)
          and np.all(table[:,:,1]<=table[:,:,2]) and np.all(table[:,:,2]<=n),"INVALID_COUNTS")
    if not fixture_only:
        qa,_=qa_index(QA)
        check(dict(zip(scenes,n))==Counter(s for s,v in qa.values()),"REQUIRES_67_COMPLETE_SCENES")
    draws=np.random.Generator(np.random.PCG64(20260628)).integers(len(scenes),size=(2000,len(scenes)))
    total=n[draws].sum(axis=1)
    # Difference of paired successes divided by the same sampled number of questions.
    contrast=np.einsum("i,ijk->jk",weights,table[:,:,1:].astype("i8"))
    pp=100*contrast[draws].sum(axis=1)/total[:,None]
    ci=np.quantile(pp,[.025,.975],axis=0,method="linear").T
    return dict(protocol_id="sqa3dc_analysis_bootstrap_v1",B=2000,seed=20260628,confidence=.95,
                unit="scene",fixture_only=fixture_only,n_scenes=len(scenes),em_pp=ci[0].tolist(),
                em_r_pp=ci[1].tolist(),sampled_qa_totals_sha256=objhash(total.tolist()),
                distribution_sha256=objhash(pp.tolist()))
