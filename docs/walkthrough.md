# Offline walkthrough

From a fresh checkout after installation, with no existing demo outputs.
Use a separate directory from the short README run.

```sh
python -B -m sqa3dc_compound registry validate
python -B -m sqa3dc_compound settings list --track V1
python -B -m sqa3dc_compound settings list --track V2
python -B -m sqa3dc_compound settings list --track V3
python -B -m sqa3dc_compound settings list --track V4
python -B -m sqa3dc_compound generate --track V4 --dry-run
python -B -m sqa3dc_compound generate --scene-id synthetic_rc --setting-id c2__den1-jit3__o-den-jit --data-root sqa3dc_compound/synthetic_fixture --cache-root demo/cache --cache-mode write
python -B -m sqa3dc_compound verify --scene-id synthetic_rc --setting-id c2__den1-jit3__o-den-jit --data-root sqa3dc_compound/synthetic_fixture --cache-root demo/cache
python -B -m sqa3dc_compound diagnostics geometry --scene-id synthetic_rc --setting-id c2__den1-jit3__o-den-jit --data-root sqa3dc_compound/synthetic_fixture --cache-root demo/cache --output demo/geometry.jsonl
python -B -m sqa3dc_compound score --track clean --predictions sqa3dc_compound/synthetic_fixture/toy_clean.jsonl --qa-root sqa3dc_compound/synthetic_fixture --model-id toy --inference-protocol-id toy --fixture-only --output demo/clean.json
python -B -m sqa3dc_compound score --track singleton --setting-id r1__den1__compound-v1 --setting-id r1__jit3__compound-v1 --predictions sqa3dc_compound/synthetic_fixture/toy_singleton.jsonl --qa-root sqa3dc_compound/synthetic_fixture --model-id toy --inference-protocol-id toy --fixture-only --output demo/single.json
python -B -m sqa3dc_compound score --track V2 --setting-id c2__den1-jit3__o-den-jit --predictions sqa3dc_compound/synthetic_fixture/toy_predictions.jsonl --qa-root sqa3dc_compound/synthetic_fixture --model-id toy --inference-protocol-id toy --fixture-only --output demo/v2.json
python -B -m sqa3dc_compound score --track V3 --setting-id c2__den1-jit3__o-den-jit --setting-id c2__den1-jit3__o-jit-den --predictions sqa3dc_compound/synthetic_fixture/toy_order.jsonl --qa-root sqa3dc_compound/synthetic_fixture --model-id toy --inference-protocol-id toy --fixture-only --output demo/v3.json
python -B -m sqa3dc_compound score --track V4 --setting-id c2__den1-jit3__o-den-jit --predictions sqa3dc_compound/synthetic_fixture/toy_predictions.jsonl --qa-root sqa3dc_compound/synthetic_fixture --model-id toy --inference-protocol-id toy --fixture-only --output demo/v4.json
python -B -m sqa3dc_compound analyze interaction --scores demo/v2.json --singleton-scores demo/single.json --clean-scores demo/clean.json --fixture-only --output demo/interaction.json
python -B -m sqa3dc_compound analyze order --scores demo/v3.json --fixture-only --output demo/order.json
python -B -m sqa3dc_compound analyze higher-order --scores demo/v4.json --fixture-only --output demo/layers.json
```

The interaction, order and layer reports are fixture-only examples, not model results.
