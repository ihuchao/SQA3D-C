from collections import defaultdict
from .analysis import validate,header
from .common import registry,selection,check
from .scoring import mean,summary_name

def higher_order(scores,*,fixture_only=False):
    validate(scores,"V4",fixture_only)
    rows=registry("V4")
    ids=scores["setting_ids_sorted"]
    layers={}
    groups=defaultdict(list)
    for k,size in zip(range(2,6),(90,270,405,243)):
        layer={sid for sid,r in rows.items() if r["k"]==k}
        check(len(layer)==size,"INVALID_LAYER")
        selected=sorted(layer.intersection(ids))
        result=dict(**selection(selected),n_settings_layer=size,
                    scope="complete" if len(selected)==size else "subset" if selected else "not_requested")
        if selected:
            label=f"Mean-k{k}" if set(selected)==layer else "subset_mean_k"
            result[("fixture_" if fixture_only else "")+label]=mean(scores["scores"],selected)
        for sid in selected:
            m=rows[sid]["members"]
            families=[item["family"] for item in m]
            profile="-".join(str(item["level"]) for item in m)
            for group in [f"profile:{profile}",f"ghost:{'gho' in families}",f"crop:{'crp' in families}",
                          *["family:"+f for f in families]]:
                groups[f"k{k}/{group}"].append(sid)
        layers[str(k)]=result
    slices={g:dict(**selection(l),descriptive_mean=mean(scores["scores"],l)) for g,l in groups.items()}
    return dict(**header(scores),per_k=layers,slices=slices,
                **{summary_name("V4",ids,fixture_only):mean(scores["scores"],ids)})
