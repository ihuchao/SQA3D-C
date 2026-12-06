"""External hash-pinned evaluator; toy lookup only for a finite demonstration."""
import os
from pathlib import Path
from types import SimpleNamespace
from .common import TOY,PINS,check,sha,read

def scorer_digest(fixture):
    return PINS["toy_oracle.json"] if fixture and not os.environ.get("SQA3DC_SCORER") else PINS["sqa3d_metric.py"]

def official(fixture=False):
    path=os.environ.get("SQA3DC_SCORER")
    if not path:
        check(fixture,"EXTERNAL_OFFICIAL_SCORER_REQUIRED")
        file=TOY/"toy_oracle.json"
        check(sha(file.read_bytes())==PINS[file.name],"TOY_DIGEST")
        table=read(file)
        def normalize(value):
            check(value in table["norm"],"OUTSIDE_TOY_VOCABULARY: provide --scorer")
            return table["norm"][value]
        def match(pred,refs):
            gold,=refs
            return table["match"][gold][pred]
    else:
        data=Path(path).read_bytes()
        check(sha(data)==PINS["sqa3d_metric.py"],"OFFICIAL_SCORER_MISMATCH")
        scope={}
        exec(compile(data,"<pinned official evaluator>","exec"),scope)
        normalize,match=scope["clean_answer"],scope["answer_match"]
    return SimpleNamespace(clean_answer=normalize,answer_match=match,SETTINGS=PINS["v1_order"])

def historical(qa_root,predictions_dir):
    from .scoring import score
    from .prediction_schema import qa_index
    from .common import lines
    qa,_=qa_index(qa_root)
    def converted():
        for k in ["clean",*PINS["v1_order"]]:
            name=("clean_reference" if k=="clean" else k)+"_predictions.jsonl"
            for r in lines(predictions_dir/name):
                q=r["question_id"]
                scene=qa[q][0]
                check(r.get("scene_id",scene)==scene,"SCENE_MISMATCH")
                yield dict(qa_id=q,scene_id=scene,replicate=0,setting_id=k,prediction=r["text"])
    return score(converted(),"V1","archived-v1","historical-step12b",qa_root)
